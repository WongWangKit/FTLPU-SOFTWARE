"""Check one Wan attention head's non-causal FP32 row softmax at a supplied score boundary."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wan_qkv_runtime_test import ROOT, execute_graph
from wan_qkv_numeric_report import compare


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--attention",choices=("self","cross"),required=True)
    cli.add_argument("--head",type=int,default=0)
    cli.add_argument("--build",type=Path,default=ROOT/"build-max")
    cli.add_argument("--target",type=Path,default=ROOT.parent/"FTLPU-CMODEL/config/ftlpu-max.json")
    args=cli.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    ref=json.loads((args.reference/"reference.json").read_text())
    prefix=args.attention+"_attn"
    def scores(precision):
        def read(which):
            name=prefix+"."+which
            array=np.fromfile(args.reference/(name+"."+precision+".f32"),"<f4").reshape(ref["outputs"][name]["shape"])
            return torch.from_numpy(array[0,args.head])
        q,k=read("q"),read("k")
        return q@k.T,q.shape[-1]**-.5
    logits,scale=scores("w8")
    logits.numpy().tofile(out/"scores.f32")
    shape=list(logits.shape)
    ty=f"tensor<{shape[0]}x{shape[1]}xf32>"
    desc=dict(dtype="f32",shape=shape)
    kernel=(f'module {{func.func @stage(%x: {ty}) -> {ty} {{'
            f'%p = "ftlpu.kernel.softmax"(%x) {{axis=-1:i64, scale={scale:.9e}:f32, causal=false}} : '
            f'({ty}) -> {ty} return %p : {ty} }} }}')
    graph=dict(format="ftlpu.logical-kernel-graph.v1",constants=[dict(**desc,file=str(out/"scores.f32"))],
               nodes=[dict(name="softmax",kernel=kernel,inputs=[dict(**desc,constant=0)],outputs=[desc])],
               outputs=[dict(**desc,node=0,output=0)])
    (out/"graph.json").write_text(json.dumps(graph,indent=2))
    summary=dict(scope="single head FP32 softmax from supplied unscaled QK scores",head=args.head,
                 attention=args.attention,shape=shape,status="running",rtol=.008,atol=2e-5,limit_relative_l2=.001)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    try:
        summary["runtime"]=execute_graph(args.build,args.target,out,f"Wan {prefix} FP32 softmax, head {args.head}")
        actual=np.fromfile(out/"actual.0.bin","<f4")
        def measure(x):
            return compare(actual,(x*scale).softmax(dim=-1).numpy().ravel(),summary["rtol"],summary["atol"])
        summary["same_precision"]=m=measure(logits)
        summary["fp32_relative_l2"]=measure(scores("fp32")[0])["relative_l2"]
        summary["max_row_sum_error"]=float(np.max(np.abs(actual.reshape(shape).sum(axis=1)-1.)))
        if np.min(actual)<0 or m["outside_tolerance"] or m["relative_l2"]>summary["limit_relative_l2"]:
            raise ValueError("softmax numerical mismatch")
        summary["status"]="passed"
    except Exception as exc:
        summary.update(status="failed",error=str(exc))
        raise
    finally:
        (out/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        main()
