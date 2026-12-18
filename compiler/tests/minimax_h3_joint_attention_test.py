"""H3 FL2VA block attention from hidden or from a separately accepted QKV boundary."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

from minimax_h3_attention_input_test import (ROOT, export_projection_plan, file_hash, fixture,
                                            native_lanes, projection_reference_order,
                                            record_h3_utilization, verify_connected_replay)
from wan_pre_ffn_test import (Graph, SafeTensorFile, bf16_bits, compare, execute_graph, ordered_gemm,
                              projection_k_page_width, recorded_metrics)
from native_mxm_reference import ordered_native_gemm
from wan_hardware_reference import normalized, probabilities
from wan_weight_quantization import dequantized_nk, quantize, scale_attributes


def bf16(x):
    return torch.as_tensor(x).bfloat16().float().numpy()


def packed_grid(text_rows, audio_steps, frames, height, width):
    """FL2VA t2va layout without keyframes; height/width count post-patch rows."""
    def spatial(n):
        ratio = n / np.sqrt(height * width)
        return 32 * np.linspace((1-ratio)/2, (1+ratio)/2, n, endpoint=False)
    heights, widths = spatial(height), spatial(width)
    positions = [(t, 0, 0) for t in range(text_rows)]
    positions += [(text_rows+i, 0, w) for w in (widths[0], widths[-1]) for i in range(audio_steps)]
    spans = np.resize([1,4,4,4,4], frames) * (5/3)
    times = text_rows + np.r_[0., np.cumsum(spans[:-1])]
    positions += [(t, h, w) for t in times for h in heights for w in widths]
    return np.array(positions, dtype=np.float32)


def rotate(x, pos, freq_dim, theta, narrow):
    # Reference follows the released rotate_half, including BF16 products and sum.
    a = torch.from_numpy(x)
    freq = 1 / theta**(torch.arange(freq_dim,dtype=torch.float32)/freq_dim)
    angles = (torch.from_numpy(pos)[:,:,None] * freq).flatten(1).repeat(1,2)
    cos, sin = angles.cos()[:,None], angles.sin()[:,None]
    if narrow:
        a, cos, sin = a.bfloat16(), cos.bfloat16(), sin.bfloat16()
    front = a[...,:cos.shape[-1]]
    lo, hi = front.chunk(2,dim=-1)
    rotated = front*cos + torch.cat((-hi,lo),dim=-1)*sin
    return torch.cat((rotated,a[...,cos.shape[-1]:]),dim=-1).float().numpy()


def context(q,k,v,word,hardware,narrow_prob=False,*,causal=False,query_position=0,lanes=None):
    def gemm(a, b):
        if lanes is None:
            return ordered_gemm(a, b, word)
        return ordered_native_gemm(a, b, word, lanes)
    result = []
    if q.shape[1] % k.shape[1] or k.shape[:2] != v.shape[:2]:
        raise ValueError("invalid grouped query attention geometry")
    if causal:
        future = np.arange(len(k))[None,:] > query_position + np.arange(len(q))[:,None]
    for h in range(q.shape[1]):
        kv = h // (q.shape[1] // k.shape[1])
        if hardware:
            dot = gemm(q[:,h],k[:,kv].T)
            if causal:
                dot[future] = -1e30
            prob = bf16(probabilities(dot,q.shape[-1]**-.5,word))
            result.append(gemm(prob,v[:,kv]))
        else:
            logits = torch.from_numpy(q[:,h]) @ torch.from_numpy(k[:,kv]).T
            if causal:
                logits.masked_fill_(torch.from_numpy(future), -torch.inf)
            p = (logits * q.shape[-1]**-.5).softmax(-1)
            if narrow_prob:
                p = p.bfloat16().float()
            result.append((p @ torch.from_numpy(v[:,kv])).numpy())
    return np.stack(result,axis=1)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--endpoint",choices=("rope","context","output"),default="output")
    cli.add_argument("--heads",type=int)
    cli.add_argument("--from-hidden",action="store_true",help="execute Q/K/V and attention in one raw-macro program")
    cli.add_argument("--cpu-projection-boundary", action="store_true",
                     help="isolate the post-projection head graph using independent W8 NMX2 inputs")
    cli.add_argument("--connected",action="store_true",help="export the symbolic Kernel Plan and bind it in a separate invocation")
    cli.add_argument("--input-plan",type=Path,help="replay a previously selected public Plan for this graph")
    cli.add_argument("--seed",type=int,default=20261126,help="BF16 hidden input seed for --from-hidden")
    cli.add_argument("--packed-shape",type=int,nargs=5,default=(2,1,1,2,2),
                     metavar=("TEXT","STEREO_STEPS","FRAMES","PATCH_H","PATCH_W"))
    cli.add_argument("--source",type=Path,default=ROOT/"results/minimax_h3_fl2va_lpu_max/qkv_s8")
    cli.add_argument("--weights",type=Path,default=ROOT.parent/"outputs/minimax_h3_fl2va/block0_qkv")
    cli.add_argument("--dit-shard",type=Path,help="official shard 1 for Q/K/V/O; --weights supplies config.json")
    cli.add_argument("--graph-fixture",type=Path,help="validate and reuse existing logical inputs without copying weights")
    cli.add_argument("--out-weights",type=Path,default=ROOT.parent/"outputs/minimax_h3_fl2va/block0_out")
    cli.add_argument("--target",type=Path,default=ROOT.parent/"FTLPU-CMODEL/config/ftlpu-max.json")
    cli.add_argument("--build",type=Path,default=ROOT/"build-max")
    cli.add_argument("--out",type=Path,required=True)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--score-existing",action="store_true",help="recheck existing outputs after verifying graph/inputs")
    mode.add_argument("--compile-only",action="store_true",help="verify raw-macro issues and stop before CModel")
    mode.add_argument("--fixture-only", action="store_true", help="write CPU boundary inputs and references only")
    args=cli.parse_args()
    cpu_boundary=args.cpu_projection_boundary
    if cpu_boundary and (args.from_hidden or args.endpoint=="output" or args.graph_fixture):
        cli.error("CPU projection boundary requires an isolated rope or context graph")
    if args.fixture_only and not cpu_boundary:
        cli.error("--fixture-only requires --cpu-projection-boundary")
    if min(args.packed_shape)<=0: cli.error("packed test requires all three modalities")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    report=dict(status="running",phase="preparing",endpoint=args.endpoint,checks={},persistent_state=[],
                command=sys.argv, compiler_entry="saved_plan" if args.input_plan or args.connected else "connected_kernel",
                rtol=.008,atol=2e-5,relative_l2_limit=.001,packed_shape=args.packed_shape)
    def save():
        tmp=out/"summary.tmp"
        tmp.write_text(json.dumps(report,indent=2))
        tmp.replace(out/"summary.json")
    save()
    try:
        cfg,prov,weight=fixture(args.weights,args.dit_shard)
        src=None if args.from_hidden or cpu_boundary else json.loads((args.source/"summary.json").read_bytes())
        pos=packed_grid(*args.packed_shape)
        tokens=len(pos)
        heads=args.heads if args.heads is not None else cfg["num_attention_heads"]
        total_heads,width=cfg["num_attention_heads"],cfg["attention_head_dim"]
        if not 0<heads<=total_heads or (args.endpoint=="output" and heads!=total_heads):
            raise ValueError("output projection requires all heads; head count outside scope")
        if src is not None and (src.get("case")!="qkv" or src["status"]!="passed" or src["tokens"]!=tokens or
             src["checkpoint_sha256"]!=prov["subset_sha256"] or src["revision"]!=prov["revision"] or
             src["target_sha256"]!=file_hash(args.target)):
            raise ValueError("mismatched upstream projection acceptance record")
        target=json.loads(args.target.read_text(encoding="utf-8-sig"))
        word=target["topology"]["tiles_per_slice"]*target["topology"]["lanes_per_tile"]
        if word!=320 or target["throughput"]["mxms_per_hemisphere"]!=2:
            raise ValueError("expected four-MXM MAX with 320 lanes")
        fd,theta=cfg["rope_freq_dim"],cfg["rope_theta"]
        eps=cfg["qk_norm_eps"]
        shape=(tokens,heads,width)
        report.update(heads=heads,head_dim=width,tokens=tokens,revision=prov["revision"],layer=prov["layer"],
                      seed=args.seed if src is None else src["seed"],target_sha256=file_hash(args.target),
                      input="seeded BF16 hidden" if src is None else "accepted projection accumulators rounded to BF16",position_ids=pos.tolist(),
                      mask="single noncausal document, all rows valid",source_outputs_sha256={})
        folder=args.graph_fixture.resolve() if args.graph_fixture else out
        graph=Graph(folder,args.score_existing or args.graph_fixture is not None)
        coords=graph.constant("positions",pos,"f32")
        narrow,full,device_nodes={}, {}, {}
        framework={}
        native={}
        if src is None:
            hidden=bf16(np.random.default_rng(args.seed).standard_normal((tokens,cfg["hidden_size"]),dtype="float32"))
            if args.from_hidden:
                hidden_value=graph.constant("hidden",bf16_bits(hidden),"bf16")
            else:
                report.update(input="CPU NMX2 BF16 Q/K/V from seeded hidden", device_projection=False,
                              weight_block=word)
            report["checkpoint_sha256"]=prov["subset_sha256"]
        else:
            report["source"]=str(args.source.resolve())
            hidden=(np.fromfile(args.source/"hidden.bf16","<u2").astype("<u4")<<16).view("<f4").reshape(tokens,-1)
        for i,tag in enumerate(("q","k","v")):
            source_weight=weight("to_"+tag)
            w=source_weight[:heads*width]
            if not args.compile_only:
                full[tag]=F.linear(torch.from_numpy(hidden),torch.from_numpy(w)).numpy().reshape(shape)
            if args.from_hidden:
                codes,scales=quantize(w,word)
                if not args.compile_only:
                    projected = F.linear(torch.from_numpy(hidden), dequantized_nk(codes,scales,word))
                    projected = bf16(projected.reshape(shape))
                    if tag=="v":
                        framework[tag]=projected
                    else:
                        norm = F.rms_norm(torch.from_numpy(projected),(width,),
                                          torch.from_numpy(weight("norm_"+tag)),eps)
                        framework[tag]=rotate(norm.numpy(),pos,fd,theta,True)
                binding=graph.constant(tag+"_weight",codes,"i8")
                attrs=f'm={tokens}:i64,k={hidden.shape[1]}:i64,n={heads*width}:i64,unit="MXM",'+scale_attributes(scales)
                acc=graph.op("to_"+tag,"matmul",[hidden_value,binding],attrs,(tokens,heads*width),"f32")
                a=graph.op(tag+"_bf16","vector_alu",[acc,acc],
                           'kind="cast",use_immediate=true,immediate=0.0:f32,reduce=false',
                           acc["shape"],"bf16")
                a=graph.reshape(tag+"_rows",a,(tokens*heads,width))
            elif cpu_boundary:
                # A head can occupy only part of a quantization block. Its
                # scale must still include the other channels in that block.
                stop=((heads*width+word-1)//word)*word
                codes,scales=quantize(source_weight[:stop],word)
                matrix=dequantized_nk(codes[:,:heads*width],scales,word).numpy().T
                x=bf16(ordered_native_gemm(hidden,matrix,word,target["topology"]["lanes_per_tile"]).reshape(shape))
                if tag!="v":
                    a=graph.constant(tag,bf16_bits(x.reshape(-1,width)),"bf16")
                else:
                    native[tag]=x
            else:
                path=args.source/f"actual.{i}.bin"
                report["source_outputs_sha256"][tag]=file_hash(path)
                x=bf16(np.fromfile(path,"<f4").reshape(tokens,total_heads,width)[:,:heads])
                if tag!="v": a=graph.constant(tag,bf16_bits(x.reshape(-1,width)),"bf16")
            if tag=="v":
                if args.from_hidden:
                    device_nodes[tag]=graph.reshape("v_batch",a,(1,*shape))
                else:
                    narrow[tag]=x
                    device_nodes[tag]=graph.constant("v",bf16_bits(x.reshape(1,*shape)),"bf16")
                continue
            gain=weight("norm_"+tag)
            gamma=graph.constant(tag+"_gamma",gain,"f32")
            n=graph.op(tag+"_norm","rms_norm",[a,gamma],f"axis=-1:i64,epsilon={eps:.9e}:f32",a["shape"],"f32")
            n=graph.reshape(tag+"_heads",n,shape)
            device_nodes[tag]=graph.op(tag+"_mm_rope","multi_axis_rope",[n,coords],
                                       f"frequencies_per_axis={fd}:i64,theta={theta:.9e}:f32",shape,"bf16")
            if not args.from_hidden and not args.compile_only:
                narrow[tag]=rotate(normalized(x,gain,eps,word),pos,fd,theta,True)
                if cpu_boundary:
                    from resident_multi_axis_norm_test import native_norm
                    native[tag]=rotate(native_norm(x,gain,eps,word),pos,fd,theta,True)
            if not args.compile_only:
                full_norm=F.rms_norm(torch.from_numpy(full[tag]),(width,),torch.from_numpy(gain),eps).numpy()
                full[tag]=rotate(full_norm,pos,fd,theta,False)
        outputs=[device_nodes["q"],device_nodes["k"]]
        keys=["q","k"]
        if args.endpoint!="rope":
            q,k=[graph.reshape(tag+"_batch",device_nodes[tag],(1,*shape)) for tag in ("q","k")]
            ctx=graph.attention("joint",q,k,device_nodes["v"],"bf16")
            if not args.compile_only:
                full["context"]=context(full["q"],full["k"],full["v"],word,False)
            if framework:
                framework["context"]=bf16(context(framework["q"],framework["k"],framework["v"],
                                                  word,False,narrow_prob=True))
            outputs.append(ctx);keys.append("context")
        if args.endpoint=="output":
            if args.dit_shard:
                p=prov
                w=weight("to_out.0")
            else:
                p=json.loads((args.out_weights/"provenance.json").read_bytes())
                path=args.out_weights/"model.safetensors"
                tag=f'transformer_blocks.{prov["layer"]}.attn.to_out.0.weight'
                if (p["repo"]!=prov["repo"] or p["layer"]!=prov["layer"] or p["revision"]!=prov["revision"] or
                        file_hash(path)!=p["subset_sha256"] or p["config_sha256"]!=prov["config_sha256"] or
                        p["tensors"][tag]["dtype"]!="BF16"):
                    raise ValueError("output projection source mismatch")
                w=SafeTensorFile(path).read(tag)
            if w.shape!=(cfg["hidden_size"],heads*width): raise ValueError("output projection shape mismatch")
            codes,scales=quantize(w,word)
            x=graph.reshape("join_heads",ctx,(tokens,heads*width))
            b=graph.constant("out_weight",codes,"i8")
            attrs=f'm={tokens}:i64,k={heads*width}:i64,n={len(w)}:i64,unit="MXM",'+scale_attributes(scales)
            outputs.append(graph.op("to_out","matmul",[x,b],attrs,(tokens,len(w)),"f32"));keys.append("out_acc")
            if not args.compile_only:
                full["out_acc"]=F.linear(torch.from_numpy(full["context"].reshape(tokens,-1)),torch.from_numpy(w)).numpy()
            if framework:
                framework["out_acc"]=F.linear(torch.from_numpy(framework["context"].reshape(tokens,-1)),
                                              dequantized_nk(codes,scales,word)).numpy()
            report["out_weight_sha256"]=p["subset_sha256"]
        if args.from_hidden and args.endpoint!="rope":
            outputs,keys=outputs[-1:],keys[-1:]
        graph.save(outputs)
        if cpu_boundary:
            report["boundary_sha256"]={Path(c["file"]).name:file_hash(Path(c["file"])) for c in graph.constants}
            if not args.compile_only:
                from native_attention_reference import native_context
                lanes=target["topology"]["lanes_per_tile"]
                if args.endpoint=="context":
                    native["context"]=bf16(np.concatenate([
                        native_context(*(native[t][:,h:h+1] for t in "qkv"),word,lanes)
                        for h in range(heads)],axis=1))
                    narrow["context"]=bf16(context(narrow["q"],narrow["k"],narrow["v"],word,True,lanes=lanes))
                if args.fixture_only:
                    for key in keys:
                        for label,values in (("native",native),("legacy",narrow)):
                            bf16_bits(values[key]).tofile(out/f"{key}.{label}.bf16")
                    report.update(status="fixture_only",phase="CPU reference, no device execution",
                                  graph_sha256=file_hash(out/"graph.json"))
                    return
        if folder != out:
            if args.score_existing:
                if file_hash(folder/"graph.json") != file_hash(out/"graph.json"):
                    raise ValueError("recorded graph differs from the supplied attention fixture")
            else:
                shutil.copyfile(folder/"graph.json",out/"graph.json")
        report["graph_sha256"]=file_hash(out/"graph.json")
        report["phase"]="compile / CModel";save()
        title=f"H3 {args.endpoint}, {tokens} tokens, {heads} heads"
        compile_args = dict(connected=True,direct_compile=True)
        if args.input_plan:
            report["plan"] = dict(file=str(args.input_plan.resolve()),sha256=file_hash(args.input_plan))
            compile_args = dict(connected=True,input_plan=args.input_plan)
        elif args.connected:
            if not args.score_existing:
                report["plan"] = export_projection_plan(args.build,args.target,out,len(outputs),True,
                                                        select_feasible=True)
            compile_args = dict(connected=True,input_plan=out/"plan.mlir")
        if args.compile_only:
            execute_graph(args.build,args.target,out,title,progress=True,compile_only=True,**compile_args)
            verify_connected_replay(out, report.get("plan"))
            report.update(status="compiled",phase="raw-macro issues verified")
            return
        report["runtime"]=(recorded_metrics(args.target,out,title) if args.score_existing else
                           execute_graph(args.build,args.target,out,title,progress=True,**compile_args))
        if not args.score_existing:
            verify_connected_replay(out, report.get("plan"))
        plan=json.loads((out/"graph_plan.json").read_bytes())
        lanes=native_lanes(out,target)
        report["native_mxm_lanes"]=lanes
        if args.from_hidden:
            for tag in ("q","k","v"):
                c,s=quantize(weight("to_"+tag)[:heads*width],word)
                acc=projection_reference_order(hidden,dequantized_nk(c,s,word).T.numpy(),
                                               word,projection_k_page_width(plan,"to_"+tag),lanes)
                x=bf16(acc.reshape(shape))
                narrow[tag]=x if tag=="v" else rotate(normalized(x,weight("norm_"+tag),eps,word),pos,fd,theta,True)
        if cpu_boundary:
            if args.endpoint=="context" and lanes!=target["topology"]["lanes_per_tile"]:
                raise ValueError("expected native MXM execution of QK and PV")
            from native_icu_export_check import check_native_exports
            required={"NVX1","NMX2"} if args.endpoint=="context" else {"NVX1"}
            report["native_images"]=check_native_exports(out/"actual.runtime.ftlpu",
                                                         out/"runtime_icu_programs",required)
            report["hardware_reference"]="native NMX2/NVX1, BF16 bit-exact"
        elif args.endpoint!="rope":
            narrow["context"]=bf16(context(narrow["q"],narrow["k"],narrow["v"],word,True,lanes=lanes))
        if args.endpoint=="output":
            narrow["out_acc"]=projection_reference_order(narrow["context"].reshape(tokens,-1),
                dequantized_nk(codes,scales,word).T.numpy(),word,projection_k_page_width(plan,"to_out"),lanes)
        report["compute_utilization"] = record_h3_utilization(out, target, report["runtime"], graph.nodes)
        for i,tag in enumerate(keys):
            p=out/f"actual.{i}.bin"
            y=(np.fromfile(p,"<f4") if tag=="out_acc" else
               (np.fromfile(p,"<u2").astype("<u4")<<16).view("<f4"))
            hw = (native if cpu_boundary else narrow)[tag]
            observed = y.reshape(hw.shape)
            def score(actual, ref):
                return compare(actual.ravel(), ref.ravel(), report["rtol"], report["atol"])
            check = dict(name=tag, elements=y.size, hardware=score(observed, hw),
                         checkpoint_fp32=score(observed, full[tag]))
            if cpu_boundary:
                check["legacy"]=score(observed,narrow[tag])
                check["native_bit_mismatches"]=int(np.count_nonzero(bf16_bits(observed)!=bf16_bits(hw)))
            if tag in framework:
                check["pytorch_same_precision"]=score(observed,framework[tag])
            text_end = args.packed_shape[0]
            audio_end = text_end + 2 * args.packed_shape[1]
            check["by_modality"] = {
                modality: score(observed[first:end], hw[first:end])
                for modality, first, end in (("text", 0, text_end), ("audio", text_end, audio_end),
                                             ("video", audio_end, tokens))
            }
            if tag in ("q", "k"):
                tail = 2 * pos.shape[1] * fd
                check["passthrough_mismatches"] = int(np.count_nonzero(observed[...,tail:] != hw[...,tail:]))
            report["checks"][tag]=check
        if cpu_boundary:
            report["legacy_within_limits"]=all(
                not c["legacy"]["outside_tolerance"] and c["legacy"]["relative_l2"]<=report["relative_l2_limit"]
                for c in report["checks"].values())
        if report["runtime"]["host_operations"]:
            raise ValueError("expected all graph operations to execute on the device")
        if any(c["hardware"]["outside_tolerance"] or c["hardware"]["relative_l2"]>report["relative_l2_limit"]
               or any(m["outside_tolerance"] or m["relative_l2"]>report["relative_l2_limit"]
                      for m in c["by_modality"].values())
               or c.get("passthrough_mismatches",0) or c.get("native_bit_mismatches",0)
               for c in report["checks"].values()):
            raise ValueError("joint attention exceeds the predeclared hardware-reference limits")
        report.update(status="passed",phase="complete")
    except Exception as exc:
        report.update(status="failed",error=str(exc))
        raise
    finally:save()


if __name__=="__main__":
    torch.set_num_threads(4)
    with torch.inference_mode(): main()
