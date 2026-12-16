"""Segmented H3 Qwen3-VL text layer 0, starting from verified CModel RoPE Q/K and V."""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from minimax_h3_attention_input_test import file_hash, record_h3_utilization
from minimax_h3_joint_attention_test import bf16, context
from minimax_h3_text_encoder_qkv_test import save_summary
from minimax_h3_visual_block_case import DEFAULT_TARGET, REVISION, compiled_report
from minimax_h3_packed_swiglu import hardware_swiglu
from wan_pre_ffn_test import (Graph, ROOT, SafeTensorFile, bf16_bits, compare, execute_graph,
                              hardware_linear, normalized, projection_k_page_width, quantize)
from wan_weight_quantization import scale_attributes
from wan_qkv_runtime_test import recorded_metrics


def read_bf16(path, shape, digest):
    if file_hash(path) != digest:
        raise ValueError(f"device boundary hash mismatch: {path}")
    data = np.fromfile(path, "<u2").reshape(shape)
    return (data.astype("<u4") << 16).view("<f4")


def read_qkv(args, report, tile):
    source = args.source.resolve()
    summary = json.loads((source / "summary.json").read_bytes())
    if summary["status"] != "passed" or summary["target_sha256"] != report["target_sha256"]:
        raise ValueError("expected an accepted Q/K/V boundary on the same target")
    if "outputs" in summary:
        if (summary["revision"] != REVISION or "pure-text RoPE" not in summary["scope"] or
                summary["input_token_ids"] != list(range(320)) or summary["weight_block"] != tile):
            raise ValueError("expected official S320 text embeddings and post-RoPE Q/K")
        checked = summary["outputs"]
    else:
        # The projection reuse comparison stores a separate bitwise comparison
        # against the original hardware-order-verified RoPE bindings.
        if summary.get("bitwise_qkv") != [True, True, True]:
            raise ValueError("missing QKV equivalence evidence")
        checked = json.loads((source / "numerical.json").read_bytes())
    data = []
    for i, (tag, heads) in enumerate(zip("qkv", (64, 8, 8))):
        check = checked[tag + "_proj"]
        if ("outputs" not in summary and
                (not check["exact"] or check["accepted_sha256"] != check["sha256"])):
            raise ValueError("unverified RoPE boundary")
        if check["hardware_order_w8"]["outside_tolerance"] or check["hardware_order_w8"]["relative_l2"] > .001:
            raise ValueError("source exceeds W8 tolerance")
        value = read_bf16(source / f"actual.{i}.bin", (320, heads, 128), check["sha256"])
        start, end = args.group_start * (heads // 8), (args.group_start + args.groups) * (heads // 8)
        value = np.ascontiguousarray(value[:args.tokens,start:end])
        data.append(value)
    report.update(kv_groups=[args.group_start, args.group_start+args.groups],
                  qkv_sha256=[checked[t+"_proj"]["sha256"] for t in "qkv"])
    return data


def gqa(args, graph, report, tile):
    data = read_qkv(args, report, tile)
    feeds = [graph.constant(tag, (value[None].view("<u4") >> 16).astype("<u2"), "bf16")
             for tag, value in zip("qkv", data)]
    result = graph.attention("text.attention", *feeds, "bf16", causal=True)
    def reference(plan):
        hw = bf16(context(*data, tile, True, causal=True))
        fp = context(*data, tile, False, causal=True)
        return hw, fp
    return result, reference


def downstream(args, graph, report, tile):
    base = args.weights
    prov = json.loads((base / "provenance.json").read_bytes())
    if (prov["repo"] != "MiniMaxAI/MiniMax-H3" or prov["revision"] != REVISION or
            prov["layer_prefix"] != "model.language_model.layers.0" or
            prov["embedding_token_ids"][:args.tokens] != list(range(args.tokens))):
        raise ValueError("expected official H3 text layer 0 weights and embedding IDs 0..S-1")
    for name, key in (("model.safetensors", "subset_sha256"), ("config.json", "config_sha256")):
        if file_hash(base / name) != prov[key]:
            raise ValueError("checkpoint hash mismatch: " + name)
    cfg = json.loads((base / "config.json").read_bytes())["text_config"]
    if cfg["attention_bias"] or cfg["hidden_act"] != "silu":
        raise ValueError("unexpected Qwen3-VL attention or FFN")
    tokens, hidden = args.tokens, cfg["hidden_size"]
    prefix = prov["layer_prefix"] + "."
    store = SafeTensorFile(base / "model.safetensors")
    report.update(subset_sha256=prov["subset_sha256"], weight_block=tile, input_token_ids=list(range(tokens)))
    def constant(name, value):
        return graph.constant(name, bf16_bits(value), "bf16")
    def weight(name):
        return store.read(prefix + name + ".weight")
    def linear(name, x):
        codes, scales = quantize(weight(name), tile)
        k, n = codes.shape
        if x["shape"] != [tokens, k]:
            raise ValueError("invalid activation for " + name)
        w = graph.constant(name + ".weight", codes, "i8")
        attrs = f'm={tokens}:i64,k={k}:i64,n={n}:i64,unit="MXM",' + scale_attributes(scales)
        acc = graph.op(name, "matmul", [x, w], attrs, [tokens,n], "f32")
        return graph.op(name + ".bf16", "vector_alu", [acc,acc],
                        'kind="cast",use_immediate=true,immediate=0.0:f32,reduce=false', [tokens,n], "bf16")
    def project(plan, name, x, hw):
        w = weight(name)
        if not hw:
            return F.linear(x, torch.from_numpy(w))
        page = projection_k_page_width(plan, name)
        params = (*quantize(w, tile), np.zeros(w.shape[0], np.float32))
        return hardware_linear(x, params, tile, page or w.shape[1], page_width=page)

    if args.stage == "block":
        ctx, ref = gqa(args, graph, report, tile)
        start = graph.reshape("context.tokens", ctx, [tokens, cfg["num_attention_heads"] * cfg["head_dim"]])
    else:
        prev = json.loads((args.source / "summary.json").read_bytes())
        expected = "context" if args.stage == "output" else "output"
        if (prev["status"] != "passed" or prev["stage"] != expected or prev["tokens"] != tokens or
                prev["target_sha256"] != report["target_sha256"] or prev["revision"] != REVISION or
                (expected == "context" and prev["kv_groups"] != [0,8]) or
                (expected == "output" and prev["subset_sha256"] != prov["subset_sha256"])):
            raise ValueError("need verified device output from " + expected)
        value = read_bf16(args.source / "actual.0.bin", prev["shape"], prev["output_sha256"]).reshape(tokens,-1)
        start = constant("input", value)
        report.update(source_sha256=prev["output_sha256"])
    if args.stage != "ffn":
        embedding = store.read("model.language_model.embed_tokens.weight")[:tokens]
        y = linear("self_attn.o_proj", start)
        x = graph.binary("residual1", constant("embedding", embedding), y, "add", "bf16")
    else:
        x = start
    if args.stage != "output":
        eps = cfg["rms_norm_eps"]
        gamma = weight("post_attention_layernorm")
        gain = graph.constant("post_attention_layernorm.weight", gamma, "f32")
        norm = graph.op("post_attention_layernorm", "rms_norm", [x,gain],
                        f"axis=-1:i64,epsilon={eps:.9e}:f32", [tokens,hidden], "bf16")
        gate = linear("mlp.gate_proj", norm)
        up = linear("mlp.up_proj", norm)
        active = graph.op("mlp.silu", "vector_alu", [gate,gate],
                          'kind="silu",use_immediate=true,immediate=0.0:f32,reduce=false', gate["shape"], "bf16")
        product = graph.binary("mlp.product", active, up, "multiply", "bf16")
        x = graph.binary("residual2", x, linear("mlp.down_proj", product), "add", "bf16")

    def reference(plan):
        inputs = ref(plan) if args.stage == "block" else (value, value)
        def compute(hw, data):
            a = torch.from_numpy(data.reshape(tokens,-1))
            if args.stage != "ffn":
                a = project(plan, "self_attn.o_proj", a, hw) + torch.from_numpy(embedding)
                if hw:
                    a = a.bfloat16().float()
            if args.stage != "output":
                r = (torch.from_numpy(normalized(a.numpy(), gamma, eps, tile)).bfloat16().float() if hw
                     else F.rms_norm(a, (hidden,), torch.from_numpy(gamma), eps))
                g = project(plan, "mlp.gate_proj", r, hw)
                u = project(plan, "mlp.up_proj", r, hw)
                z = hardware_swiglu(u, g) if hw else F.silu(g) * u
                a = a + project(plan, "mlp.down_proj", z, hw)
                if hw:
                    a = a.bfloat16().float()
            return a.numpy()
        return compute(True, inputs[0]), compute(False, inputs[1])
    return x, reference


def run(args, report):
    out = args.out.resolve()
    target = json.loads(args.target.read_text(encoding="utf-8-sig"))
    tile = target["topology"]["tiles_per_slice"] * target["topology"]["lanes_per_tile"]
    if tile != 320:
        raise ValueError("the S320 fixture requires the MAX W8 tile")
    graph = Graph(out, verify_existing=args.score_existing)
    builder = gqa if args.stage == "context" else downstream
    output, reference = builder(args, graph, report, tile)
    graph.save([output])
    title = f"H3 text layer 0 S{args.tokens} {args.stage}"
    report.update(shape=output["shape"], phase="compile and execute",
                  inputs=[dict(shape=c["shape"], sha256=file_hash(Path(c["file"]))) for c in graph.constants])
    if args.emit_kernel:
        exe = args.build.resolve() / "compiler" / ("ftlpu-graph-compile.exe" if os.name == "nt" else "ftlpu-graph-compile")
        with (out/"emit-kernel.log").open("wb") as log:
            subprocess.run([exe, "--input", "graph.json", "--emit-kernel", "--output", "kernel.mlir"],
                           cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
        report.update(status="imported", phase="Kernel IR only", kernel_sha256=file_hash(out/"kernel.mlir"))
        return
    if args.score_existing:
        previous = json.loads((out / "summary.json").read_bytes())
        if previous.get("target_sha256") != report["target_sha256"]:
            raise ValueError("recorded target differs")
        runtime = recorded_metrics(args.target, out, title)
    else:
        save_summary(out, report)
        runtime = execute_graph(args.build, args.target, out, title, progress=True,
                                connected=True, direct_compile=True, compile_only=args.compile_only)
    if args.compile_only:
        report.update(compiled_report(args.build, out, connected=True, input_plan=True))
        return
    report.update(runtime=runtime, phase="numerical check")
    if not args.score_existing:
        save_summary(out, report)
    if runtime["host_operations"]:
        raise ValueError("unexpected host operation")
    path = out / "actual.0.bin"
    digest = file_hash(path)
    actual = read_bf16(path, output["shape"], digest).ravel()
    hw, fp = reference(json.loads((out / "graph_plan.json").read_bytes()))
    def metrics(ref):
        return compare(actual, np.asarray(ref).ravel(), report["rtol"], report["atol"])
    check = metrics(hw)
    report.update(output_sha256=digest, hardware_order=check, fp32_same_input=metrics(fp),
                  compute_utilization=record_h3_utilization(out, target, runtime, graph.nodes))
    if (not np.isfinite(actual).all() or not np.isfinite(hw).all() or check["outside_tolerance"]
            or check["relative_l2"] > report["limit_relative_l2"]):
        raise ValueError("device output exceeds hardware-order tolerance")
    report.update(status="passed", phase="verified")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--build", type=Path, default=ROOT / "build-max")
    cli.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    cli.add_argument("--stage", choices=("context", "output", "ffn", "block"), default="context",
                     help="block starts from verified RoPE Q/K and V and ends after the FFN residual")
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--tokens", type=int, default=320)
    cli.add_argument("--group-start", type=int, default=0)
    cli.add_argument("--groups", type=int, default=8)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--emit-kernel", action="store_true", help="stop at connected Kernel IR, before physical planning")
    mode.add_argument("--compile-only", action="store_true")
    mode.add_argument("--score-existing", action="store_true")
    args = cli.parse_args()
    if args.stage != "context" and (args.weights is None or args.groups != 8):
        cli.error("O projection and FFN require --weights and all 8 KV groups")
    if not 0 < args.tokens <= 320 or not 0 <= args.group_start < args.group_start + args.groups <= 8:
        cli.error("select a nonempty causal prefix and valid KV groups")
    if args.source.resolve() == args.out.resolve():
        cli.error("source and output must be different")
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(status="running", stage=args.stage, source=str(args.source.resolve()), revision=REVISION,
                  target_sha256=file_hash(args.target), tokens=args.tokens, persistent_state=[],
                  rtol=.008, atol=2e-5, limit_relative_l2=.001)
    try:
        torch.set_num_threads(2)
        with torch.inference_mode():
            run(args, report)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        if args.score_existing:
            (args.out / "recheck.json").write_text(json.dumps(report, indent=2) + "\n")
        else:
            save_summary(args.out, report)


if __name__ == "__main__":
    main()
