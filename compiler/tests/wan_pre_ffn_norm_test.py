"""Run Wan's last-axis normalization at an explicit attention residual boundary."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from wan_qkv_runtime_test import ROOT, SafeTensorFile, execute_graph
from wan_qkv_numeric_report import compare


def graph(out, residual, gain, shift, epsilon):
    constants, args, types = [], [], []
    for name, value in [("residual", residual), ("gain", gain), ("shift", shift)]:
        path = out / (name + ".f32")
        value.astype("<f4", copy=False).tofile(path)
        desc = dict(dtype="f32", shape=list(value.shape))
        args.append(dict(**desc, constant=len(constants)))
        constants.append(dict(**desc, file=str(path)))
        types.append("tensor<" + "x".join(map(str, value.shape)) + "xf32>")
    signature = ", ".join(f"%a{i}: {ty}" for i,ty in enumerate(types))
    source = (f'module {{ func.func @layer_norm({signature}) -> {types[0]} {{ '
              f'%r = "ftlpu.kernel.layer_norm"(%a0,%a1,%a2) {{epsilon = {epsilon:.9e} : f32}} : '
              f'({", ".join(types)}) -> {types[0]} return %r : {types[0]} }} }}')
    result = dict(dtype="f32", shape=list(residual.shape))
    return dict(format="ftlpu.logical-kernel-graph.v1", constants=constants,
                nodes=[dict(name="layer_norm", kernel=source, inputs=args, outputs=[result])],
                outputs=[dict(**result,node=0,output=0)])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=ROOT.parent / "outputs/wan2_2_ti2v_5b/block0")
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--site", choices=["cross_input","ffn_input"], default="ffn_input")
    cli.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    cli.add_argument("--build", type=Path, default=ROOT / "build-max")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    meta = json.loads((args.reference / "reference.json").read_text())
    path = args.weights / "model.safetensors"
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != meta["checkpoint_sha256"]:
            raise ValueError("checkpoint differs from the reference")
    store = SafeTensorFile(path)
    prefix = f'blocks.{meta["layer"]}.'
    _, tokens, dim = meta["shape"]
    def read(name):
        return np.fromfile(args.reference / (name + ".f32"), "<f4")
    if args.site == "ffn_input":
        e = read("projected_timestep").reshape(6,dim) + store.read(prefix + "modulation").reshape(6,dim)
        gain, shift = 1 + e[4], e[3]
        residual_name = "cross_residual"
    else:
        gain, shift = (store.read(prefix + "norm3." + key) for key in ("weight","bias"))
        residual_name = "self_residual"
    x = read(residual_name + ".w8").reshape(tokens,dim)
    eps = json.loads((args.weights / "config.json").read_text())["eps"]
    (out / "graph.json").write_text(json.dumps(graph(out,x,gain,shift,eps)))
    summary = dict(status="running", scope="isolated FP32 LayerNorm with supplied channel gain and shift",
                   input=residual_name, endpoint=args.site, shape=list(x.shape), persistent_state=[],
                   checkpoint_sha256=meta["checkpoint_sha256"], rtol=.008,atol=2e-5,relative_l2_limit=.001)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    try:
        summary["runtime"] = execute_graph(args.build,args.target,out,f"Wan {args.site} LayerNorm, {tokens} tokens")
        actual = np.fromfile(out/"actual.0.bin","<f4")
        summary["same_precision"] = m = compare(actual,read(args.site + ".w8"),summary["rtol"],summary["atol"])
        summary["fp32_relative_l2"] = compare(actual,read(args.site + ".fp32"),summary["rtol"],summary["atol"])["relative_l2"]
        if m["outside_tolerance"] or m["relative_l2"] > summary["relative_l2_limit"]:
            raise ValueError("FP32 normalization mismatch at " + args.site)
        summary["status"] = "passed"
    except Exception as exc:
        summary.update(status="failed",error=str(exc))
        raise
    finally:
        (out / "summary.json").write_text(json.dumps(summary,indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
