"""Device graph from a supplied attention context through O, residual, and LayerNorm."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from wan_qkv_runtime_test import (ROOT, SafeTensorFile, bf16_bits, compare_recorded_inputs,
                                  execute_graph, prepare, quantize_linear, recorded_metrics)
from wan_qkv_numeric_report import compare, ordered_gemm
from wan_hardware_reference import normalized


def run(args, out, recorded=None):
    branch = args.attention + "_out"
    meta = prepare(args.weights, args.reference, out, "bias", branch)
    graph = json.loads((out / "graph.json").read_text())
    projected = graph["outputs"][0]
    rows, dim = projected["shape"]
    src = SafeTensorFile(args.weights / "model.safetensors")
    block = f'blocks.{meta["layer"]}.'
    eps = json.loads((args.weights / "config.json").read_text())["eps"]

    def read(name):
        return np.fromfile(args.reference / (name + ".f32"), "<f4")

    def const(name, values, dtype="f32"):
        values = np.ascontiguousarray(values, dtype={"f32":"<f4","bf16":"<u2","i8":"i1"}[dtype])
        path = out / (name + "." + dtype)
        values.tofile(path)
        desc = dict(shape=list(values.shape), dtype=dtype)
        graph["constants"].append(dict(**desc, file=str(path)))
        return dict(**desc, constant=len(graph["constants"])-1)

    def node(name, op, attrs, inputs, dtype="f32"):
        def ty(t):
            return "tensor<" + "x".join(map(str,[*t["shape"],t["dtype"]])) + ">"
        out_type = dict(shape=[rows,dim],dtype=dtype)
        signature = ", ".join(f"%x{i}: {ty(x)}" for i,x in enumerate(inputs))
        operands = ", ".join(f"%x{i}" for i in range(len(inputs)))
        types = ", ".join(map(ty,inputs))
        kernel = (f'module {{func.func @stage({signature}) -> {ty(out_type)} {{'
                  f'%y = "ftlpu.kernel.{op}"({operands}) {{{attrs}}} : ({types}) -> {ty(out_type)} '
                  f'return %y : {ty(out_type)} }} }}')
        graph["nodes"].append(dict(name=name,kernel=kernel,inputs=inputs,outputs=[out_type]))
        return dict(**out_type,node=len(graph["nodes"])-1,output=0)

    def binary(name, lhs, rhs, kind):
        attrs = f'kind="{kind}", use_immediate=false, immediate=0.0:f32, reduce=false, ftlpu.vector_require_fp32'
        return node(name,"vector_alu",attrs,[lhs,rhs])

    embedding = read("projected_timestep").reshape(6,dim) + src.read(block+"modulation").reshape(6,dim)
    value = projected
    if args.attention == "self":
        skip = read("hidden").reshape(rows,dim)
        value = binary("self_attn.output_gate",value,const("gate",embedding[2:3]),"multiply")
        gain, shift = [src.read(block + "norm3." + k) for k in ("weight","bias")]
        end = "cross_input"
    else:
        skip = read("self_residual.w8").reshape(rows,dim)
        gain, shift = 1 + embedding[4], embedding[3]
        end = "ffn_input"
    residual = binary(args.attention+"_residual",value,const("skip",skip),"add")
    norm = node(end,"layer_norm",f"epsilon={eps:.9e}:f32",[residual,const("gain",gain),const("shift",shift)],
                "bf16" if args.through_cross_query else "f32")
    graph["outputs"] = [projected,residual,norm]
    if args.through_cross_query:
        q_weight, q_scale = quantize_linear(src.read(block+"cross_attn.q.weight"))
        q_bias = src.read(block+"cross_attn.q.bias")
        q_gain = src.read(block+"cross_attn.norm_q.weight")
        mm = node("cross_attn.q","matmul",f'm={rows}:i64,n={dim}:i64,k={dim}:i64,unit="MXM",rhs_scale={q_scale:.9e}:f32',
                  [norm,const("cross_q",q_weight,"i8")])
        bias = node("cross_attn.q.bias","bias_add","",[mm,const("cross_q_bias",bf16_bits(q_bias),"bf16")],"bf16")
        graph["outputs"].append(node("cross_attn.q.norm","rms_norm",f"axis=-1:i64,epsilon={eps:.9e}:f32",
                                     [bias,const("cross_q_gain",q_gain)]))
    (out / "graph.json").write_text(json.dumps(graph,indent=2))
    actual_dir=recorded or out
    if recorded: compare_recorded_inputs(out,recorded)
    summary = dict(scope="supplied attention context, residual and channel modulation -> output projection, residual, LayerNorm",
                   attention=args.attention, endpoint="cross_attn.q" if args.through_cross_query else end,
                   shape=[rows,dim], persistent_state=[],
                   checkpoint_sha256=meta["checkpoint_sha256"],status="running",
                   rtol=meta["rtol"],atol=meta["atol"],limit_relative_l2=meta["limit_relative_l2"])
    def save():
        (actual_dir / "summary.json").write_text(json.dumps(summary,indent=2))
    save()
    try:
        title=f"Wan {args.attention} attention output to {end}"
        summary["runtime"] = recorded_metrics(args.target,recorded,title) if recorded else execute_graph(args.build,args.target,out,title)
        topo = json.loads(args.target.read_text(encoding="utf-8-sig"))["topology"]
        tile = topo["tiles_per_slice"] * topo["lanes_per_tile"]
        def bf16(path):
            return (np.fromfile(path,"<u2").astype("u4") << 16).view("f4")
        x = bf16(out/"activations.bf16").reshape(rows,dim)
        w8 = torch.from_numpy(np.fromfile(out/"o.i8","i1").reshape(dim,dim)).float()
        scale = torch.tensor(meta["outputs"][0]["scale"]).bfloat16().float()
        w = (w8*scale).bfloat16().float().numpy()
        o = (torch.from_numpy(ordered_gemm(x,w,tile)) + torch.from_numpy(bf16(out/"o.bias.bf16"))).bfloat16().float()
        residual_ref = torch.from_numpy(skip) + (o * torch.from_numpy(embedding[2]) if args.attention=="self" else o)
        norm_ref = torch.from_numpy(normalized(residual_ref.numpy(),gain,eps,tile,shift))
        op_names = [args.attention+"_attn",args.attention+"_residual",end]
        summary["checks"] = {}
        expected_outputs=[o,residual_ref,norm_ref]
        if args.through_cross_query:
            norm_ref=norm_ref.bfloat16().float()
            expected_outputs[2]=norm_ref
            qw=(torch.from_numpy(q_weight).float()*torch.tensor(q_scale).bfloat16().float()).bfloat16().float().numpy()
            q=torch.from_numpy(ordered_gemm(norm_ref.numpy(),qw,tile))
            q=(q+torch.from_numpy(q_bias).bfloat16().float()).bfloat16().float()
            op_names.append("cross_attn.q")
            expected_outputs.append(torch.from_numpy(normalized(q.numpy(),q_gain,eps,tile)))
        for i,(name,expected) in enumerate(zip(op_names,expected_outputs)):
            path = actual_dir / f"actual.{i}.bin"
            actual = bf16(path) if graph["outputs"][i]["dtype"]=="bf16" else np.fromfile(path,"<f4")
            def score(ref):
                return compare(actual,ref.reshape(-1),summary["rtol"],summary["atol"])
            def reference(precision):
                values=read(name+"."+precision)
                if name=="cross_attn.q":
                    _,_,heads,width=meta["shape"]
                    values=values.reshape(heads,rows,width).transpose(1,0,2).copy()
                if i==2 and args.through_cross_query and precision=="w8":
                    values=torch.from_numpy(values).bfloat16().float().numpy()
                return values
            item = dict(hardware_order_w8=score(expected.numpy()),pytorch_w8=score(reference("w8")),
                        fp32_relative_l2=score(reference("fp32"))["relative_l2"])
            summary["checks"][name] = item
        for name,item in summary["checks"].items():
            m = item["hardware_order_w8"]
            if m["outside_tolerance"] or m["relative_l2"] > summary["limit_relative_l2"]:
                raise ValueError("hardware-order W8 mismatch at " + name)
        summary["status"]="passed"
    except Exception as exc:
        summary.update(status="failed",error=str(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--attention",choices=("self","cross"),required=True)
    cli.add_argument("--through-cross-query",action="store_true",
                     help="Feed the self-attention residual and normalized activation directly into cross Q")
    cli.add_argument("--verify-existing",action="store_true",help="Recheck recorded device outputs after verifying the graph and every constant")
    cli.add_argument("--weights",type=Path,default=ROOT.parent/"outputs/wan2_2_ti2v_5b/block0")
    cli.add_argument("--reference",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--build",type=Path,default=ROOT/"build-max")
    cli.add_argument("--target",type=Path,default=ROOT.parent/"FTLPU-CMODEL/config/ftlpu-max.json")
    args=cli.parse_args()
    if args.through_cross_query and args.attention!="self":
        cli.error("--through-cross-query requires --attention self")
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    with torch.inference_mode():
        if args.verify_existing:
            with TemporaryDirectory(dir=args.build) as temp:
                run(args,Path(temp).resolve(),args.out.resolve())
        else:
            run(args,args.out.resolve())
