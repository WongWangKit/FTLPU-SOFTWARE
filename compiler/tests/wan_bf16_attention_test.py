"""Exercise the QK, softmax and PV chain with independent official head inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wan_pre_ffn_test import Graph, ROOT, bf16_bits, compare, execute_graph, ordered_gemm
from wan_hardware_reference import probabilities
from wan_qkv_runtime_test import recorded_metrics


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--reference",type=Path,required=True)
    cli.add_argument("--attention",choices=("self","cross"),default="self")
    cli.add_argument("--heads",type=int,default=1)
    cli.add_argument("--query-tokens",type=int)
    cli.add_argument("--key-tokens",type=int)
    cli.add_argument("--output-dtype",choices=("f32","bf16"),default="f32")
    cli.add_argument("--verify-existing",action="store_true",help="Score the recorded device outputs with the same graph and constants")
    cli.add_argument("--build",type=Path,default=ROOT/"build-max")
    cli.add_argument("--target",type=Path,default=ROOT.parent/"FTLPU-CMODEL/config/ftlpu-max.json")
    args=cli.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    g=Graph(out,args.verify_existing); inputs=[]; data=[]
    ref=json.loads((args.reference/"reference.json").read_text())
    prefix=args.attention+"_attn."
    for i,tag in enumerate(("q","k","v")):
        name=prefix+tag
        a=np.fromfile(args.reference/(name+".w8.f32"),"<f4").reshape(ref["outputs"][name]["shape"]).transpose(0,2,1,3)
        t=args.query_tokens if i==0 else args.key_tokens
        a=np.ascontiguousarray(a[:,:t,:args.heads,:])
        inputs.append(g.constant(tag,bf16_bits(a) if i==2 else a,"bf16" if i==2 else "f32"))
        data.append(torch.from_numpy(a).bfloat16().float())
    result=g.attention("attention",*inputs,args.output_dtype);g.save([result])
    shapes=[v["shape"] for v in inputs]
    summary=dict(status="running",scope="BF16 Q/K/P/V non-causal attention, FP32 accumulation",
                 context_dtype=args.output_dtype,shapes=shapes,persistent_state=[],
                 model=ref["repository"],revision=ref["revision"],layer=ref["layer"],
                 checkpoint_sha256=ref["checkpoint_sha256"])
    def save(): (out/"summary.json").write_text(json.dumps(summary,indent=2))
    save()
    try:
        title=f"Wan {args.attention} attention"
        summary["runtime"]=recorded_metrics(args.target,out,title) if args.verify_existing else execute_graph(args.build,args.target,out,title)
        q,k,v=data; y=[]; torch_y=[]
        topo=json.loads(args.target.read_text(encoding="utf-8-sig"))["topology"]
        tile=topo["tiles_per_slice"]*topo["lanes_per_tile"]
        for h in range(q.shape[2]):
            dot=ordered_gemm(q[0,:,h].numpy(),k[0,:,h].numpy().T,tile)
            p=torch.from_numpy(probabilities(dot,q.shape[-1]**-.5,tile)).bfloat16().float()
            y.append(ordered_gemm(p.numpy(),v[0,:,h].numpy(),tile))
            torch_prob=((q[0,:,h]@k[0,:,h].T)*(q.shape[-1]**-.5)).softmax(-1).bfloat16().float()
            torch_y.append((torch_prob@v[0,:,h]).numpy())
        expected=np.stack(y,axis=1)
        pytorch_expected=np.stack(torch_y,axis=1)
        if args.output_dtype=="bf16":
            expected=torch.from_numpy(expected).bfloat16().float().numpy()
            pytorch_expected=torch.from_numpy(pytorch_expected).bfloat16().float().numpy()
            a=(np.fromfile(out/"actual.0.bin","<u2").astype("u4")<<16).view("f4")
        else:
            a=np.fromfile(out/"actual.0.bin","<f4")
        expected.tofile(out/"expected.f32")
        m=summary["hardware_order_w8"]=compare(a,expected.ravel(),.008,2e-5)
        summary["pytorch_w8"]=compare(a,pytorch_expected.ravel(),.008,2e-5)
        # An FP32 context from the official checkpoint includes the projection
        # quantization error. A truncated key set needs its own softmax denominator.
        source=prefix+"k"
        if k.shape[1]==ref["outputs"][source]["shape"][2]:
            name=prefix+"context"
            f=np.fromfile(args.reference/(name+".fp32.f32"),"<f4").reshape(ref["outputs"][name]["shape"])
            f=f[0,:q.shape[1]].reshape(q.shape[1],-1,q.shape[-1])[:,:q.shape[2]]
            summary["fp32"]=compare(a,f.ravel(),.008,2e-5)
        if m["outside_tolerance"] or m["relative_l2"]>.001: raise ValueError("context mismatch")
        summary["status"]="passed"
    except Exception as e:
        summary.update(status="failed",error=str(e))
        raise
    finally: save()


if __name__=="__main__":
    torch.set_num_threads(4)
    with torch.inference_mode(): main()
