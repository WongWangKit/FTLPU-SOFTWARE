"""Attention at a shared T2VA request boundary. No row-local softmax."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from frontend_h3_attention_test import load_attention, digest, export_model, WEIGHTS
from ftlpu_frontend.attention import attention_bshd
from h3_packed_grid import packed_grid


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_boundary(root, cfg):
    # The row request describes the input, not a chain from FFN output to Q.
    req = json.loads((root / "request.json").read_bytes())
    prompt = root / "tokenizer/prompt.json"
    tok = root / "tokenizer/tokenizer.json"
    p = json.loads(prompt.read_bytes())
    require(digest(prompt) == req["prompt_sha256"] and digest(tok) == p["tokenizer_sha256"]
            and req["revision"] == p["revision"] == "12253298adb81e36757eabebb81d2ba1c0cc70cc"
            and p["repo"] == "MiniMaxAI/MiniMax-H3" and not p["add_special_tokens"], "provenance")
    ids = Tokenizer.from_file(str(tok)).encode(p["prompt"], add_special_tokens=False).ids
    require(ids == p["ids"], "tokenizer")
    width, height = req["resolution_wh"]
    fps, frames = req["fps"], req["requested_frames"]
    require(height == 480 and frames == fps*5 and width % 32 == 0 and
            cfg["patch_size"] == [1, 2, 2], "video layout")
    aligned = frames + (5-frames) % 17
    temporal = (aligned-5)//17*5+2
    steps = round(aligned*40/fps)
    require(req["aligned_frames"] == aligned and req["video_latents"] == temporal, "frame alignment")
    pos = packed_grid(len(ids), steps, temporal, height//32, width//32)
    packed = dict(text=len(ids), audio=2*steps, video=temporal*(height//32)*(width//32), total=len(pos))
    require(req["packed_rows"] == packed == p["packed_rows"] and
            req["shape"] == [len(pos), cfg["hidden_size"]], "row counts")
    source = root / "boundary.bf16"
    require(digest(source) == req["input_sha256"] and source.stat().st_size == 2*np.prod(req["shape"]),
            "activation bytes")
    hidden = torch.from_numpy(np.fromfile(source, "<u2")).view(torch.bfloat16).reshape(req["shape"])
    require(torch.isfinite(hidden).all(), "invalid activation")
    origin = {k: v for k, v in req.items() if k not in ("bindings", "scope")}
    origin.update(scope="block 0 projected joint attention", repo=p["repo"], tensors=WEIGHTS,
                  positions_sha256=hashlib.sha256(pos).hexdigest(), state=[])
    return (torch.from_numpy(pos), hidden), origin


@torch.inference_mode()
def reference(model, inputs, dest):
    """Only split independent queries and heads. Preserve full key and PV reductions."""
    pos, hidden = inputs
    n = len(hidden)
    shape = (1, n, model.heads, model.width)
    q = model.rotary(model.q(hidden), pos, model.q_gain).reshape(shape)
    k = model.rotary(model.k(hidden), pos, model.k_gain).reshape(shape)
    v = model.v(hidden).reshape(shape)
    for name, data in (("q", q), ("k", k), ("v", v)):
        data[:, :, 0].contiguous().view(torch.uint16).numpy().tofile(dest / (name + ".bf16"))
    context = torch.empty_like(q)
    print("Q/K/V", list(q.shape), flush=True)
    for start in range(0, model.heads, 4):
        heads = slice(start, start+4)
        for first in range(0,n,320):
            window = slice(first, first+320)
            context[:,window,heads] = attention_bshd(q[:,window,heads], k[:,:,heads], v[:,:,heads])
        print("checked heads through", min(start+4, model.heads), flush=True)
    local = attention_bshd(q[:,:320], k[:,:320], v[:,:320])
    delta = int((local != context[:,:320]).sum())
    require(delta > 0, "local attention control failed to distinguish cross-block inputs")
    context.contiguous().view(torch.uint16).numpy().tofile(dest / "context.bf16")
    out = model.out(context.reshape(n,-1), output_dtype=torch.float32)
    require(out.shape == hidden.shape and torch.isfinite(out).all(), "output")
    data = dest / "pytorch.f32"
    out.numpy().tofile(data)
    result = dict(scope="PyTorch W8 reference only", shape=list(out.shape), dtype="f32",
                  finite=out.numel(), sha256=digest(data), first320_context_diff=delta,
                  first320_elements=local.numel(), key_length=n, heads=model.heads,
                  probability_dtype="bf16", state=[], context=digest(dest / "context.bf16"),
                  head0={k: digest(dest / (k + ".bf16")) for k in "qkv"})
    (dest / "pytorch.json").write_text(json.dumps(result, indent=2))
    print(result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","request","out"):
        cli.add_argument("--"+name, type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--reference", action="store_true")
    mode.add_argument("--native-reference", action="store_true",
                      help="verify native arithmetic on CPU using only the PyTorch inputs and weights")
    cli.add_argument("--opt", type=Path)
    cli.add_argument("--config", type=Path)
    # Optional deployment budgets go to the public row planner. The model
    # supplies neither a fixed tile nor a K/V placement.
    budgets = ("row_storage_bytes", "row_tile_trials", "row_ingress_mbps", "row_egress_mbps")
    for key in budgets:
        cli.add_argument("--" + key.replace("_", "-"), type=int)
    args = cli.parse_args()
    torch.set_num_threads(4)
    model, cfg = load_attention(args.weights)
    inputs, origin = read_boundary(args.request,cfg)
    print(origin["packed_rows"], origin["input_sha256"], flush=True)
    dest = args.out.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    if args.reference:
        return reference(model,inputs,dest)
    if args.native_reference:
        if not args.config:
            cli.error("--native-reference needs --config for the target reduction order")
        from frontend_projected_reference import reference as native_reference

        result = native_reference(model, inputs, json.loads(args.config.read_bytes()))
        require(result["input_sha256"] == origin["input_sha256"] and
                result["positions_sha256"] == origin["positions_sha256"], "reference operand mismatch")
        result.update(model=origin, target_sha256=digest(args.config))
        (dest / "native.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print("Native CPU reference", result["shape"], result["output"])
        return
    (dest / "boundary.json").write_text(json.dumps(origin,indent=2))
    if not args.opt or not args.config:
        cli.error("--opt and --config are needed for the Kernel export")
    # Do not expand the whole sequence in the connected planner. Full
    # eager verification allocates [1,H,S,S]. The independent reference
    # above splits queries, never the softmax domain.
    opt = args.opt.resolve()
    bundle = dest / "bundle"
    export_model(model, bundle, example_inputs=inputs, attention_precision="bf16_qkp",
                 backend_pipeline="ftlpu-row-program", backend_tool=opt,
                 backend_options=dict(target_config=args.config, sxm_architecture="fifo",
                                      icu_compression="raw-macro", mxm_execution="ws",
                                      **{k: getattr(args, k) for k in budgets if getattr(args, k) is not None}),
                 input_provenance=origin, verify_numerics=False)
    manifest = json.loads((bundle / "row_program.json").read_bytes())
    fragments = bundle / "row_program.json.d/program"
    plan = json.loads((fragments / "tiles.json").read_bytes())
    require(manifest["program_sha256"] == digest(fragments / "program.json") and
            manifest["kernel_sha256"] == digest(bundle / "model.kernel.mlir") and
            manifest["group"] == plan["query_groups"][0]["live"] and
            not manifest["device_execution"], "projected row program mismatch")
    rows = 0
    for stripe in plan["stripes"]:
        require(stripe["row"] == rows and 0 < stripe["live"] <= plan["word"] and
                stripe["keys"] == len(inputs[0]), "incomplete global attention")
        rows += stripe["live"]
    require(rows == len(inputs[0]) and plan["heads"] == model.heads and
            plan["width"] == model.width and plan["device_program"] is False, "invalid tiling contract")
    print("Kernel templates", rows, plan["heads"], len(plan["stripes"]))


if __name__ == "__main__":
    main()
