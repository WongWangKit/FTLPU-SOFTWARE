"""Restartable raw-macro CModel chain for one official H3 Visual VAE decoder block."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from minimax_h3_attention_input_test import file_hash, record_h3_utilization
from minimax_h3_visual_block_case import DEFAULT_TARGET, DEFAULT_WEIGHTS, VAE_RESULTS, canonical_input, load_block
from minimax_h3_visual_block_attention import (attention_output_reference, build_attention_output, build_qkv,
                                               context, geometry, reference_attention)
from minimax_h3_visual_block_ffn import VisualBlockFFN
from wan_pre_ffn_test import ROOT, Graph, bf16_bits, compare, execute_graph


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(path)


def as_float(bits):
    return (bits.astype("<u4") << 16).view("<f4")


def run(args):
    grid = args.grid
    case = "x".join(map(str, grid))
    root = (args.out or VAE_RESULTS / f"block0_{case}" / "segmented").resolve()
    root.mkdir(parents=True, exist_ok=True)
    hidden = canonical_input(grid)
    store, cfg, src, prov, target, tile = load_block(args.weights, args.target)
    rows, heads, dim, *_ = geometry(cfg, src, grid)
    width = heads * dim
    ffn = VisualBlockFFN(store, cfg, tile)
    env = dict(target=file_hash(args.target), checkpoint=prov["subset_sha256"], grid=grid)
    for name in ("compiler/ftlpu-graph-compile", "compiler/ftlpu-compile",
                 "runtime/compiled_stage_file_runner", "runtime/ftlpu_icu_program_export"):
        env[name] = file_hash(args.build / (name + (".exe" if os.name == "nt" else "")))
    for name in ("minimax_h3_visual_block_chain.py", "minimax_h3_visual_block_attention.py",
                 "minimax_h3_visual_block_ffn.py", "wan_pre_ffn_test.py"):
        env[name] = file_hash(Path(__file__).with_name(name))

    summary = root / "summary.json"
    record = dict(status="running", grid=grid, shape=list(hidden.shape), model=prov["repo"],
                  revision=prov["revision"], stages={}, persistent_state=[], row_chunk=args.row_chunk,
                  heads_per_program=args.heads, atol=2e-5, rtol=.008, limit_relative_l2=.001,
                  first_input_sha256=file_hash(VAE_RESULTS / f"input_{case}" / "actual.0.bin"))
    save(summary, record)

    def stage(name, operands, builder, reference, *, accepted_root=None):
        folder = (accepted_root or root) / name
        if accepted_root is None:
            folder.mkdir(exist_ok=True)
        record["current_stage"] = name
        save(summary, record)
        graph = Graph(folder, verify_existing=accepted_root is not None)
        inputs = [graph.constant(label, bits, "bf16") for label, bits in operands]
        outputs = builder(graph, *inputs)
        graph.save(outputs, projection_consumer_overlap=True)
        graph_digest = hashlib.sha256((folder / "graph.json").read_bytes())
        for constant in graph.constants:
            graph_digest.update(bytes.fromhex(file_hash(Path(constant["file"]))))
        signature = dict(env, graph_sha256=graph_digest.hexdigest())
        evidence = ["runtime.pipeline.csv", "runtime_icu_programs/index.csv", "test.ftlpu", "graph_plan.json",
                    *(f"actual.{i}.bin" for i in range(len(outputs)))]
        stamp = folder / "accepted.json"
        prior = json.loads(stamp.read_bytes()) if stamp.is_file() else {}
        if accepted_root is not None:
            # Reusing a verified device boundary across compiler builds is allowed only
            # when the logical graph, every constant and all prior evidence match.
            for key in ("target", "checkpoint", "grid", "graph_sha256"):
                if prior.get("signature", {}).get(key) != signature[key]:
                    raise ValueError(f"mismatched {name} boundary: {key}")
        reuse = ((accepted_root is not None or prior.get("signature") == signature) and all((folder / path).is_file() and
                 file_hash(folder / path) == prior["files"].get(path) for path in evidence))
        if accepted_root is not None and not reuse:
            raise ValueError("incomplete prior CModel evidence for " + name)
        if reuse:
            runtime, utilization = prior["runtime"], prior["utilization"]
        else:
            runtime = execute_graph(args.build, args.target, folder, "H3 Visual VAE " + name, progress=True,
                                    connected=True, direct_compile=True)
            utilization = record_h3_utilization(folder, target, runtime, graph.nodes)
        plan = json.loads((folder / "graph_plan.json").read_bytes())
        actual = [np.fromfile(folder / f"actual.{i}.bin", "<u2").reshape(out["shape"])
                  for i, out in enumerate(outputs)]
        references, checks = {}, {}
        for hw, label in ((True, "hardware_order_w8"), (False, "checkpoint_fp32")):
            refs = reference(plan, hw)
            references[hw] = refs
            checks[label] = []
            for bits, ref in zip(actual, refs, strict=True):
                a = as_float(bits)
                if a.size != ref.size or not np.isfinite(a).all() or not np.isfinite(ref).all():
                    raise ValueError(f"{name} invalid device output or reference")
                checks[label].append(compare(a.ravel(), ref.ravel(), .008, 2e-5))
        if any(x["outside_tolerance"] or x["relative_l2"] > .001 for x in checks["hardware_order_w8"]):
            save(root / (name + ".failed_checks.json"), checks)
            raise ValueError(name + " exceeds hardware-order W8 tolerances")
        if not reuse:
            save(stamp, dict(signature=signature, files={p:file_hash(folder / p) for p in evidence},
                             runtime=runtime, utilization=utilization))
        record["stages"][name] = dict(checks=checks, runtime=runtime, utilization=utilization,
             inputs={k:file_hash(folder / f"{k}.bf16") for k,_ in operands}, pipeline=str(folder/"runtime.pipeline.csv"),
             icu=str(folder/"runtime_icu_programs/index.csv"), reused=reuse, prior_build=accepted_root is not None)
        save(summary, record)
        return actual, references

    hidden_bits = bf16_bits(hidden.numpy())
    ranges = [(i, min(i+args.row_chunk, rows)) for i in range(0, rows, args.row_chunk)]
    shape = (rows, heads, dim)
    qkv = [np.empty(shape, "<u2") for _ in range(3)]
    ref_qkv = {hw:[np.empty(shape, "<f4") for _ in range(3)] for hw in (True, False)}
    try:
        for start, end in ranges:
            name = f"qkv_rows_{start}_{end}"
            def build(g, x):
                return build_qkv(g, x, store, cfg, src, grid, tile, start)
            def reference(plan, hw):
                return reference_attention(hidden[start:end], store, cfg, src, grid, plan, tile,
                                           hw, qkv_only=True, start=start)
            actual, refs = stage(name, [("embedding", hidden_bits[start:end])], build, reference,
                                 accepted_root=args.accepted_qkv)
            for i in range(3):
                qkv[i][start:end] = actual[i][0]
                for hw in ref_qkv:
                    ref_qkv[hw][i][start:end] = refs[hw][i]
        ctx = np.empty(shape, "<u2")
        ref_ctx = {hw:np.empty(shape, "<f4") for hw in ref_qkv}
        for first in range(0, heads, args.heads):
            end = min(first+args.heads, heads)
            operands = [(tag, t[None, :, first:end, :]) for tag,t in zip(("q","k","v"), qkv)]
            def build(g, q, k, v):
                return [g.attention("visual.attention", q, k, v, "bf16")]
            def reference(plan, hw):
                result = context(*(t[:,first:end] for t in ref_qkv[hw]), tile, hw)
                return [as_float(bf16_bits(result)) if hw else result]
            actual, refs = stage(f"context_heads_{first}_{end}", operands, build, reference)
            ctx[:,first:end] = actual[0][0]
            for hw in ref_ctx:
                ref_ctx[hw][:,first:end] = refs[hw][0]
        post_ffn = np.empty((rows, width), "<u2")
        gold = {hw:np.empty((rows, width), "<f4") for hw in ref_ctx}
        for start, end in ranges:
            operands = [("embedding", hidden_bits[start:end]), ("context", ctx[None,start:end])]
            def build(g, x, attention):
                a = build_attention_output(g, x, attention, store, tile)
                return [ffn.append(g, a)]
            def reference(plan, hw):
                a = attention_output_reference(hidden[start:end], torch.from_numpy(ref_ctx[hw][start:end]),
                                               store, plan, tile, hw)
                return [ffn.reference(a, plan, hw).numpy()]
            actual, refs = stage(f"out_ffn_rows_{start}_{end}", operands, build, reference)
            post_ffn[start:end] = actual[0]
            for hw in gold:
                gold[hw][start:end] = refs[hw][0]
        post_ffn.tofile(root / "post_ffn.bf16")
        a = as_float(post_ffn)
        for hw, label in ((True,"hardware_order_w8"), (False,"checkpoint_fp32")):
            record[label] = {k:compare(a[r].ravel(), gold[hw][r].ravel(), .008, 2e-5)
                             for k,r in (("all",slice(None)), ("video",slice(None,-5)),
                                         ("register",slice(-5,-1)), ("cls",slice(-1,None)))}
        if any(c["outside_tolerance"] or c["relative_l2"] > .001 for c in record["hardware_order_w8"].values()):
            raise ValueError("connected block output exceeds the hardware-order W8 tolerance")
        record.update(status="passed", output_sha256=file_hash(root / "post_ffn.bf16"))
        del record["current_stage"]
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        save(summary, record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--grid", nargs=3, type=int, default=[7,16,16])
    cli.add_argument("--row-chunk", type=int, default=320)
    cli.add_argument("--heads", type=int, default=4)
    cli.add_argument("--accepted-qkv", type=Path,
                     help="read-only prior device QKV stages, rechecked against official tensors and CPU references")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    cli.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    cli.add_argument("--build", type=Path, default=ROOT / "build-max")
    args = cli.parse_args()
    if args.accepted_qkv:
        args.accepted_qkv = args.accepted_qkv.resolve()
        if not args.out or args.out.resolve() == args.accepted_qkv:
            cli.error("--accepted-qkv requires a separate --out")
    if min(*args.grid, args.row_chunk, args.heads) < 1:
        cli.error("grid and segment sizes must be positive")
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(args)
