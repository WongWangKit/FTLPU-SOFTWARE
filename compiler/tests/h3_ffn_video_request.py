"""H3 FL2VA no-keyframe request. Only the layer-0 FFN is exported."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from frontend_h3_ffn_test import checkpoint, load_fixture, export_model, digest


def require(ok, why):
    if not ok:
        raise ValueError(why)


def request(prompt, tokenizer, weights):
    cfg, info, _ = checkpoint(weights)
    p = json.loads(prompt.read_bytes())
    require(p["revision"] == info["revision"] and p["repo"] == info["repo"], "revision")
    require(digest(tokenizer) == p["tokenizer_sha256"] and not p["add_special_tokens"], "tokenizer")
    t = Tokenizer.from_file(str(tokenizer))
    ids = t.encode(p["prompt"], add_special_tokens=False).ids
    require(ids == p["ids"] and t.decode(ids) == p["prompt"], "text mismatch")
    width, height, fps, seconds = 832, 480, 24, 5
    frames = fps * seconds
    # H3 encodes 17n+5 frames as 5n+2 temporal samples.
    aligned = frames + (5 - frames) % 17
    temporal = (aligned - 5) // 17 * 5 + 2
    require(cfg["patch_size"] == [1, 2, 2] and width % 32 == height % 32 == 0, "patch grid")
    video = temporal * (height // 32) * (width // 32)
    audio = 2 * round(aligned * 40 / fps)
    total = len(ids) + video + audio
    packed = dict(text=len(ids), audio=audio, video=video, total=total)
    require(packed == p["packed_rows"], "stale geometry")
    return dict(scope="layer 0 FFN only, T2VA layout", resolution_wh=[width, height],
                fps=fps, requested_frames=frames, aligned_frames=aligned, video_latents=temporal,
                packed_rows=packed, prompt_sha256=digest(prompt), revision=p["revision"],
                state=[], shape=[total, cfg["hidden_size"]])


def prepare(out, req, incoming):
    path = out / "boundary.bf16"
    if incoming:
        require(incoming.stat().st_size == 2 * int(np.prod(req["shape"])), "wrong BF16 byte count")
        bits = np.memmap(incoming, mode="r", dtype="<u2")
        for start in range(0,len(bits),320*req["shape"][1]):
            part = bits[start:start+320*req["shape"][1]]
            require(not np.any((part & 0x7f80) == 0x7f80), "non-finite BF16 input")
        require(path.resolve() != incoming.resolve(), "keep external input separate")
        if not path.exists():
            path.write_bytes(incoming.read_bytes())
        require(digest(path) == digest(incoming), "different boundary on disk")
        req.update(input_source="supplied boundary", original=str(incoming))
    else:
        seed = 12253298
        x = np.random.default_rng(seed).standard_normal(req["shape"], dtype=np.float32)
        bits = torch.from_numpy(x).bfloat16().view(torch.int16).numpy()
        if not path.exists():
            bits.tofile(path)
        require(digest(path) == hashlib.sha256(bits).hexdigest(), "different seed or input")
        req.update(input_source="synthetic BF16, no upstream model execution", seed=seed)
    req.update(input_sha256=digest(path))
    return path


def check_inputs(out, req, device):
    x = np.memmap(out / "boundary.bf16", mode="r", dtype="<u2", shape=tuple(req["shape"]))
    g = json.loads((device / "graph_plan.json").read_bytes())
    inputs = [b for b in g["input_sources"] if b["logical_argument"] == 0]
    inputs.sort(key=lambda b: b["source_offset"])
    rows = inputs[0]["shape"][0]
    require(rows == 320 and g["final_output_sources"][0]["shape"] == [rows, x.shape[1]], "ABI")
    src = (device / "inputs.txt").read_text().splitlines()
    records = []
    for i, start in enumerate(range(0, len(x), rows)):
        part = out / "stripes" / f"request{i}"
        listing = (part / "inputs.txt").read_text().splitlines()
        indices = {b["binding_index"] for b in inputs}
        require(len(listing) == len(src) and all(Path(a) == Path(b) for n,(a,b)
                in enumerate(zip(listing, src)) if n not in indices), "constant changed")
        live = min(len(x)-start, rows)
        offset = 0
        for b in inputs:
            require(b["dtype"] == "bf16" and b["source_offset"] == offset, "column order")
            original = x[start:start+live, offset:offset+b["shape"][1]]
            actual = np.fromfile(listing[b["binding_index"]], "<u2").reshape(b["shape"])
            n = original.shape[1]
            require(np.array_equal(original, actual[:live, :n]) and
                    not actual[live:].any() and not actual[:, n:].any(), "input data or padding")
            offset += n
        require(offset == x.shape[1], "lost columns")
        records.append(dict(index=i, row=start, live=live, padding=rows-live,
                            sha256=hashlib.sha256(x[start:start+live]).hexdigest()))
    return dict(tiles=records, valid_rows=sum(r["live"] for r in records),
                physical_rows=len(records)*rows, input_bytes=x.nbytes,
                package=digest(device / "model.ftlpum"), program=digest(device / "task0.ftlpu"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ["prompt", "tokenizer", "weights", "out"]:
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--input", type=Path)
    cli.add_argument("--device", type=Path, help="audit a C++ row_stripe_io_test pack")
    cli.add_argument("--opt", type=Path, help="export and verify the entire logical sequence")
    cli.add_argument("--plan-rows", type=int, help="try direct backend planning of this many real input rows")
    cli.add_argument("--target-config", type=Path)
    args = cli.parse_args()
    if args.plan_rows is not None and not (args.target_config and args.opt):
        cli.error("direct planning needs --target-config and --opt")
    torch.set_num_threads(2)
    req = request(args.prompt, args.tokenizer, args.weights)
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    source = prepare(out, req, args.input)
    if args.device:
        req["bindings"] = check_inputs(out, req, args.device)
    if args.plan_rows is None:
        (out / "request.json").write_text(json.dumps(req, indent=2)+"\n", encoding="utf8")
    print(req["packed_rows"], req["input_sha256"], flush=True)
    if args.opt:
        model, x, origin = load_fixture(args.weights, source, False, 320, True, rows=req["shape"][0])
        origin["request"] = {k:v for k,v in req.items() if k != "bindings"}
        if args.plan_rows is not None:
            n = args.plan_rows
            require(0 < n <= x.shape[0], "out of range row prefix")
            origin["prefix_rows"] = n
            export_model(model, out / f"plan{n}", example_inputs=(x[:n].clone(),),
                         backend_tool=args.opt.resolve(), input_provenance=origin,
                         backend_pipeline="ftlpu-kernel-to-plan",
                         backend_options=dict(target_config=args.target_config.resolve(),
                                              icu_compression="raw-macro",
                                              sxm_architecture="fifo", mxm_execution="ws"))
            return
        bundle = out / "sequence"
        export_model(model, bundle, example_inputs=(x,), backend_tool=args.opt.resolve(),
                     input_provenance=origin, backend_pipeline="ftlpu-verify-kernel")
        abi = json.loads((bundle / "bindings.json").read_bytes())
        require([p["kind"] for p in abi["patterns"]] == ["block_linear", "packed_swiglu", "block_linear"]
                and abi["patterns"][1]["silu_algorithm"] == "direct_sigmoid"
                and abi["operands"][1]["independent_halves"]
                and not abi["operands"][2].get("independent_halves"), "unsupported FFN")


if __name__ == "__main__":
    main()
