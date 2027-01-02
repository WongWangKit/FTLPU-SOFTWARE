"""Run a real Q subrange against the entire K/V space through the PyTorch exporter."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from frontend_h3_video_attention_test import (read_boundary, load_attention, digest, require,
                                              attention_bshd, export_model)
from frontend_stage_replay_test import compile_tasks
import os


class JointHead(torch.nn.Module):
    def forward(self, q, k, v):
        return attention_bshd(q, k, v)


@torch.inference_mode()
def heads(model, inputs, output):
    pos, hidden = inputs
    width = model.width
    for name, op, gain in (("q",model.q,model.q_gain), ("k",model.k,model.k_gain), ("v",model.v,None)):
        # Use prequantized codes, including the scales of the full storage block.
        from ftlpu_frontend.block_linear import BlockLinear
        proj = BlockLinear(op.codes[:width], op.scales[:1], op.block)
        data = proj(hidden)
        if gain is not None:
            from ftlpu_frontend.attention import head_rms_norm, multi_axis_rope
            x = head_rms_norm(data, gain, model.epsilon)
            data = multi_axis_rope(x[:,None,:], pos, model.freq, model.theta)
        path = output / (name + ".bf16")
        data.contiguous().view(torch.uint16).numpy().tofile(path)
        print(name,digest(path),flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("request","weights","build","target","out"):
        cli.add_argument("--"+key, type=Path,required=True)
    cli.add_argument("--first",type=int,default=0)
    cli.add_argument("--queries",type=int,default=320)
    cli.add_argument("--keys",type=int)
    args=cli.parse_args()
    torch.set_num_threads(2)
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    cache=root/"inputs"
    if not cache.exists():
        cache.mkdir()
        model,cfg=load_attention(args.weights)
        inputs,source=read_boundary(args.request,cfg)
        heads(model,inputs,cache)
        source["tensors_bf16"]={k:digest(cache/(k+".bf16")) for k in "qkv"}
        (cache/"provenance.json").write_text(json.dumps(source,indent=2))
        del inputs,model
    source=json.loads((cache/"provenance.json").read_bytes())
    require(digest(args.request/"boundary.bf16")==source["input_sha256"],"changed boundary")
    n=source["shape"][0]
    first,count,keys=args.first,args.queries,args.keys or n
    require(0<=first<first+count<=keys<=n,"bounds")
    data=[]
    for key in "qkv":
        path=cache/(key+".bf16")
        require(digest(path)==source["tensors_bf16"][key],"head boundary")
        x=torch.from_numpy(np.fromfile(path,"<u2")).view(torch.bfloat16).reshape(1,n,1,128)
        data.append((x[:,first:first+count] if key=="q" else x[:,:keys]).clone())
    dest=root/f"q{first}-{count}-kv{keys}"
    dest.mkdir()
    suffix=".exe" if os.name=="nt" else ""
    tools=args.build.resolve()/"compiler"
    settings=dict(target_config=args.target.resolve(),icu_compression="raw-macro",
                  sxm_architecture="fifo",mxm_execution="ws")
    bundle=dest/"bundle"
    export_model(JointHead().eval(),bundle,example_inputs=tuple(data),attention_precision="bf16_qkp",
                 backend_pipeline="ftlpu-kernel-to-plan",backend_tool=tools/("ftlpu_opt"+suffix),
                 backend_options=settings,verify_numerics=True,rtol=0,atol=0,
                 input_provenance=dict(source=source,head=0,queries=[first,first+count],keys=keys))
    info=compile_tasks(tools/("ftlpu-compile"+suffix),settings,bundle/"bound.kernel.mlir",dest/"device")
    (dest/"compile.json").write_text(json.dumps(info,indent=2))
    print(info["tasks"])


if __name__=="__main__":
    main()
