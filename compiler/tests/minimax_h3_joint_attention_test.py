"""H3 CPU boundary fixtures and offline scoring of archived joint attention executions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from minimax_h3_attention_input_test import (ROOT, RecordedAttention, file_hash, fixture,
                                            native_lanes, projection_reference_order,
                                            record_h3_utilization, verify_connected_replay)
from wan_pre_ffn_test import (SafeTensorFile, bf16_bits, compare, ordered_gemm,
                              projection_k_page_width, recorded_metrics)
from native_mxm_reference import ordered_native_gemm
from wan_hardware_reference import normalized, probabilities
from wan_weight_quantization import dequantized_nk, quantize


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
    cli.add_argument("--from-hidden",action="store_true",help="score a recording that includes Q/K/V projection")
    cli.add_argument("--cpu-projection-boundary", action="store_true",
                     help="isolate the post-projection head graph using independent W8 NMX2 inputs")
    cli.add_argument("--input-plan",type=Path,help="verify the recorded Plan digest before scoring")
    cli.add_argument("--seed",type=int,default=20261126,help="BF16 hidden input seed for --from-hidden")
    cli.add_argument("--packed-shape",type=int,nargs=5,default=(2,1,1,2,2),
                     metavar=("TEXT","STEREO_STEPS","FRAMES","PATCH_H","PATCH_W"))
    cli.add_argument("--source",type=Path,default=ROOT/"results/minimax_h3_fl2va_lpu_max/qkv_s8")
    cli.add_argument("--weights",type=Path,default=ROOT.parent/"outputs/minimax_h3_fl2va/block0_qkv")
    cli.add_argument("--dit-shard",type=Path,help="official shard 1 for Q/K/V/O; --weights supplies config.json")
    cli.add_argument("--graph-fixture",type=Path,help="validate and reuse existing logical inputs without copying weights")
    cli.add_argument("--out-weights",type=Path,default=ROOT.parent/"outputs/minimax_h3_fl2va/block0_out")
    cli.add_argument("--target",type=Path,default=ROOT.parent/"FTLPU-CMODEL/config/ftlpu-max.json")
    cli.add_argument("--out",type=Path,required=True)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--score-existing",action="store_true",help="recheck existing outputs after verifying graph/inputs")
    mode.add_argument("--fixture-only", action="store_true", help="write CPU boundary inputs and references only")
    args=cli.parse_args()
    cpu_boundary=args.cpu_projection_boundary
    if cpu_boundary and (args.from_hidden or args.endpoint=="output" or args.graph_fixture):
        cli.error("CPU projection boundary requires an isolated rope or context graph")
    if args.fixture_only and (not cpu_boundary or args.input_plan):
        cli.error("--fixture-only requires --cpu-projection-boundary and no recorded Plan")
    if min(args.packed_shape)<=0: cli.error("packed test requires all three modalities")
    out=args.out.resolve()
    if args.score_existing:
        if not (out/"graph.json").is_file():
            cli.error("--score-existing requires a recorded graph and device artifacts in --out")
    else:
        if out.exists() and any(out.iterdir()):
            cli.error("CPU fixtures require an empty output directory")
        out.mkdir(parents=True,exist_ok=True)
    report=dict(status="running",phase="preparing",endpoint=args.endpoint,checks={},persistent_state=[],
                command=sys.argv, compiler_entry="cpu_reference" if args.fixture_only else "recorded_execution",
                rtol=.008,atol=2e-5,relative_l2_limit=.001,packed_shape=args.packed_shape)
    def save():
        destination = out/("rescore.json" if args.score_existing else "summary.json")
        tmp = destination.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=2))
        tmp.replace(destination)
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
        archive = RecordedAttention(folder,out) if args.score_existing else None
        if cpu_boundary:
            report["boundary_sha256"] = {}

        def boundary(filename, data):
            if archive:
                archive.verify_input(filename, data)
            else:
                np.ascontiguousarray(data).tofile(out/filename)
            if cpu_boundary:
                report["boundary_sha256"][filename] = file_hash(folder/filename)

        boundary("positions.f32",pos)
        narrow,full={}, {}
        framework={}
        native={}
        if src is None:
            hidden=bf16(np.random.default_rng(args.seed).standard_normal((tokens,cfg["hidden_size"]),dtype="float32"))
            if args.from_hidden:
                boundary("hidden.bf16",bf16_bits(hidden))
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
            full[tag]=F.linear(torch.from_numpy(hidden),torch.from_numpy(w)).numpy().reshape(shape)
            if args.from_hidden:
                codes,scales=quantize(w,word)
                projected = F.linear(torch.from_numpy(hidden), dequantized_nk(codes,scales,word))
                projected = bf16(projected.reshape(shape))
                if tag=="v":
                    framework[tag]=projected
                else:
                    norm = F.rms_norm(torch.from_numpy(projected),(width,),
                                      torch.from_numpy(weight("norm_"+tag)),eps)
                    framework[tag]=rotate(norm.numpy(),pos,fd,theta,True)
                archive.verify_projection("to_"+tag,"hidden.bf16",tag+"_weight.i8",codes,scales,tokens)
                archive.verify_cast(tag+"_bf16","to_"+tag,(tokens,heads*width))
                archive.verify_node(tag+"_rows","reshape",(tag+"_bf16",),(tokens*heads,width),"bf16")
            elif cpu_boundary:
                # A head can occupy only part of a quantization block. Its
                # scale must still include the other channels in that block.
                stop=((heads*width+word-1)//word)*word
                codes,scales=quantize(source_weight[:stop],word)
                matrix=dequantized_nk(codes[:,:heads*width],scales,word).numpy().T
                x=bf16(ordered_native_gemm(hidden,matrix,word,target["topology"]["lanes_per_tile"]).reshape(shape))
                if tag!="v":
                    boundary(tag+".bf16",bf16_bits(x.reshape(-1,width)))
                else:
                    native[tag]=x
            else:
                path=args.source/f"actual.{i}.bin"
                report["source_outputs_sha256"][tag]=file_hash(path)
                x=bf16(np.fromfile(path,"<f4").reshape(tokens,total_heads,width)[:,:heads])
                if tag!="v":
                    boundary(tag+".bf16",bf16_bits(x.reshape(-1,width)))
            if tag=="v":
                if args.from_hidden:
                    archive.verify_node("v_batch","reshape",("v_rows",),(1,*shape),"bf16")
                else:
                    narrow[tag]=x
                    boundary("v.bf16",bf16_bits(x.reshape(1,*shape)))
                continue
            gain=weight("norm_"+tag)
            boundary(tag+"_gamma.f32",gain)
            if archive:
                rows=tag+"_rows" if args.from_hidden else tag+".bf16"
                archive.verify_node(tag+"_norm","rms_norm",(rows,tag+"_gamma.f32"),
                                    (tokens*heads,width),"f32",f"axis=-1:i64,epsilon={eps:.9e}:f32")
                archive.verify_node(tag+"_heads","reshape",(tag+"_norm",),shape,"f32")
                archive.verify_node(tag+"_mm_rope","multi_axis_rope",(tag+"_heads","positions.f32"),
                                    shape,"bf16",f"frequencies_per_axis={fd}:i64,theta={theta:.9e}:f32")
            if not args.from_hidden:
                narrow[tag]=rotate(normalized(x,gain,eps,word),pos,fd,theta,True)
                if cpu_boundary:
                    from resident_multi_axis_norm_test import native_norm
                    native[tag]=rotate(native_norm(x,gain,eps,word),pos,fd,theta,True)
            full_norm=F.rms_norm(torch.from_numpy(full[tag]),(width,),torch.from_numpy(gain),eps).numpy()
            full[tag]=rotate(full_norm,pos,fd,theta,False)
        outputs=["q_mm_rope","k_mm_rope"]
        keys=["q","k"]
        if args.endpoint!="rope":
            if archive:
                for tag in ("q","k"):
                    archive.verify_node(tag+"_batch","reshape",(tag+"_mm_rope",),(1,*shape),"bf16")
                operands=("q_batch","k_batch","v_batch" if args.from_hidden else "v.bf16")
                archive.verify_node("joint","flash_attention",operands,(1,*shape),"bf16",
                                    f'scale={width**-.5:.9e}:f32,causal=false,query_position=0:i64,'
                                    'operand_precision="bf16_qkp"')
            full["context"]=context(full["q"],full["k"],full["v"],word,False)
            if framework:
                framework["context"]=bf16(context(framework["q"],framework["k"],framework["v"],
                                                  word,False,narrow_prob=True))
            outputs.append("joint");keys.append("context")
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
            archive.verify_node("join_heads","reshape",("joint",),(tokens,heads*width),"bf16")
            archive.verify_projection("to_out","join_heads","out_weight.i8",codes,scales,tokens)
            outputs.append("to_out");keys.append("out_acc")
            full["out_acc"]=F.linear(torch.from_numpy(full["context"].reshape(tokens,-1)),torch.from_numpy(w)).numpy()
            if framework:
                framework["out_acc"]=F.linear(torch.from_numpy(framework["context"].reshape(tokens,-1)),
                                              dequantized_nk(codes,scales,word)).numpy()
            report["out_weight_sha256"]=p["subset_sha256"]
        if args.from_hidden and args.endpoint!="rope":
            outputs,keys=outputs[-1:],keys[-1:]
        if archive:
            archive.verify_outputs(outputs)
            report["graph_sha256"]=archive.sha256
        if cpu_boundary:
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
                report.update(status="fixture_only",phase="CPU reference, no device execution")
                return
        report["phase"]="scoring recorded execution";save()
        title=f"H3 {args.endpoint}, {tokens} tokens, {heads} heads"
        if args.input_plan:
            previous=json.loads((out/"summary.json").read_bytes())
            plan_record=previous.get("plan",{})
            if plan_record.get("sha256")!=file_hash(args.input_plan):
                raise ValueError("recorded lowering did not use the supplied Plan")
            verify_connected_replay(out,plan_record)
            report["plan"]=plan_record
        report["runtime"]=recorded_metrics(args.target,out,title)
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
        report["compute_utilization"] = record_h3_utilization(out, target, report["runtime"], archive.nodes)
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
