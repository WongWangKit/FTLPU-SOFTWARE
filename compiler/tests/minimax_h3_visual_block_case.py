"""Official H3 Visual VAE decoder block 0, from post-embedding tokens to post-FFN tokens."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import torch

from minimax_h3_attention_input_test import file_hash, record_h3_utilization
from wan_pre_ffn_test import Graph, ROOT, SafeTensorFile, bf16_bits, compare, execute_graph

REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
VAE_SHARD = "diffusion_pytorch_model-00001-of-00003.safetensors"
VAE_SHA256 = "72f4c6be84ac0674f27398cde991dd9d719762f3952c4921aa66b2ce542f6374"
VAE_CONFIG_SHA256 = "78f67deec3d63aae807f2bfe7154bc1e26f6372cb20b63265fcbae1b62bb5745"
VAE_SOURCE_SHA256 = "66c68f541e6578ce613ce7a0fc985eb59097038829e49f7535e6d08e6d95ab12"
VAE_RESULTS = ROOT / "results/minimax_h3_fl2va_lpu_max/video_vae"
DEFAULT_WEIGHTS = ROOT.parent / "outputs/minimax_h3_fl2va/visual_decoder_block0"
DEFAULT_TARGET = ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json"


def compiled_report(build, out, *, connected=False, input_plan=False):
    exporter = build.resolve() / "runtime" / ("ftlpu_icu_program_export" + (".exe" if os.name == "nt" else ""))
    folder = "static_icu_programs"
    with (out / "static_icu_program_export.log").open("wb") as log:
        subprocess.run([exporter, "test.ftlpu", folder, "--compute-imem-segments"],
                       cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (out / folder / "index.csv").open(newline="") as index:
        queues = list(csv.DictReader(index))
    binary = out / "test.ftlpu"
    verification_log = "plan-to-executable.log" if input_plan else "ftlpu-translate.log"
    verification = re.search(r"functional_issues=(\d+) max_cycle=(\d+)", (out / verification_log).read_text())
    if not verification:
        raise ValueError("missing raw-macro verification result in " + verification_log)
    if connected:
        logical_nodes = len(json.loads((out / "graph.json").read_bytes())["nodes"])
        physical_domains = len(json.loads((out / "graph_plan.json").read_bytes())["nodes"])
        static_cycles = int(verification[2]) + 1
        cycle_basis = "raw_macro_max_cycle_plus_one"
    else:
        schedule = re.search(r"(\d+) logical nodes, (\d+) physical domains, cycles=(\d+)",
                             (out / "ftlpu-graph-compile.log").read_text())
        if not schedule:
            raise ValueError("missing compiler schedule summary")
        logical_nodes, physical_domains, static_cycles = map(int, schedule.groups())
        cycle_basis = "compiler_schedule_cursor"
    issues = sum(int(q["expanded_fu_issues"]) for q in queues)
    if issues != int(verification[1]):
        raise ValueError("exported FU issues differ from the verified binary")
    return dict(status="compiled", phase="raw-macro issues verified", logical_nodes=logical_nodes,
                physical_domains=physical_domains, static_cycles=static_cycles, static_cycle_basis=cycle_basis,
                verified_fu_issues=issues,
                last_fu_issue_cycle=int(verification[2]), program_bytes=binary.stat().st_size,
                program_sha256=file_hash(binary), static_icu_index=f"{folder}/index.csv",
                queues=len(queues), active_queues=sum(int(q["active"]) for q in queues),
                imem_words=sum(int(q["imem_words"]) for q in queues))


def load_block(weights, target_path):
    # The original revision stores block 0 in the first VAE shard and the
    # source geometry under FL2VA. No locally repacked weight subset required.
    if (weights / "vae" / VAE_SHARD).is_file():
        checkpoint = weights / "vae" / VAE_SHARD
        config = weights / "vae/config.json"
        source = weights / "FL2VA/video_vae/source/config.json"
        prov = dict(repo="MiniMaxAI/MiniMax-H3", revision=REVISION,
                    layer_prefix="decoder.transformer_blocks.0", subset_sha256=VAE_SHA256,
                    config_sha256=VAE_CONFIG_SHA256, source_config_sha256=VAE_SOURCE_SHA256,
                    shard=VAE_SHARD)
    else:
        prov = json.loads((weights / "provenance.json").read_bytes())
        checkpoint = weights / "model.safetensors"
        config = weights / "config.json"
        source = weights / "source_config.json"
    if (prov["revision"] != REVISION or prov["repo"] != "MiniMaxAI/MiniMax-H3"
            or prov.get("layer_prefix") != "decoder.transformer_blocks.0"):
        raise ValueError("expected pinned official Visual VAE decoder block 0")
    for path, key in ((config, "config_sha256"), (source, "source_config_sha256"),
                      (checkpoint, "subset_sha256")):
        if file_hash(path) != prov[key]:
            raise ValueError(f"official H3 checksum mismatch for {path}")
    cfg = json.loads(config.read_bytes())
    src = json.loads(source.read_bytes())
    vit = src["vit_decoder_kwargs"]
    if (cfg["_class_name"] != "AutoencoderKLMiniMaxH3" or src["causal_decoder"]
            or vit["ffn_activation_fn"] != "silu" or not vit["ffn_use_gated"]
            or vit["norm_type"] != "rms_norm" or vit["qk_norm_type"] != "rms_norm"
            or not vit["norm_affine"] or vit["qk_norm_affine"]
            or vit["heads"] != cfg["decoder_num_attention_heads"]
            or vit["dim_head"] != cfg["decoder_attention_head_dim"]):
        raise ValueError("unsupported H3 Visual VAE decoder configuration")
    target = json.loads(target_path.read_text(encoding="utf-8-sig"))
    tile = target["topology"]["lanes_per_tile"] * target["topology"]["tiles_per_slice"]
    if tile != 320:
        raise ValueError("this numerical acceptance uses 320x320 W8 blocks on LPU-MAX")
    return SafeTensorFile(checkpoint), cfg, src, prov, target, tile


def canonical_input(grid, path=None):
    if path is None:
        folder = VAE_RESULTS / ("input_" + "x".join(map(str, grid)))
        s = json.loads((folder / "summary.json").read_bytes())
        if (s["status"] != "passed" or s["boundary"] != "input" or s["grid"] != list(grid)
                or s["revision"] != REVISION or s["output_dtype"] != "bf16"):
            raise ValueError("expected an accepted Visual VAE decoder token embedding")
        path = folder / "actual.0.bin"
    raw = np.fromfile(path, dtype="<u2")
    count = math.prod(grid) + 5
    if raw.size != count * 2048:
        raise ValueError(f"expected {count} BF16 tokens of width 2048 in {path}")
    x = (raw.astype("<u4") << 16).view("<f4").reshape(count, 2048)
    if not np.isfinite(x).all():
        raise ValueError("non-finite decoder input")
    return torch.from_numpy(x)


def run(args):
    from minimax_h3_visual_block_attention import build_attention, reference_attention

    grid = tuple(args.grid)
    store, cfg, src, prov, target, tile = load_block(args.weights, args.target)
    hidden = canonical_input(grid, args.hidden)
    hw_input = args.hidden or VAE_RESULTS / ("input_" + "x".join(map(str, grid))) / "actual.0.bin"
    out = (args.out or VAE_RESULTS / ("block0_" + "x".join(map(str, grid))) / args.stage).resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(status="running", scope="Visual VAE decoder block 0", stage=args.stage, model=prov["repo"], revision=REVISION,
                   grid=grid, input_shape=list(hidden.shape), output_shape=list(hidden.shape),
                   hidden_sha256=file_hash(hw_input), weight_sha256=prov["subset_sha256"],
                   target_sha256=file_hash(args.target), persistent_state=[], batch_size=1,
                   weight_scale_block=tile, storage_dtype="bf16", accumulation_dtype="f32",
                   atol=2e-5, rtol=0.008, limit_relative_l2=0.001)

    if args.checkpoint_reference_only:
        # This result is independent of the target's K-paging and accumulation
        # order. Keep it separate from the device run and its acceptance status.
        a = reference_attention(hidden, store, cfg, src, grid, {}, tile, hardware=False)
        refs = {"post_attention": a}
        if args.stage == "block":
            from minimax_h3_visual_block_ffn import VisualBlockFFN
            refs["post_ffn"] = VisualBlockFFN(store, cfg, tile).reference(a, {}, hardware=False)
        checks = {}
        for name, tensor in refs.items():
            if tensor.shape != hidden.shape or not torch.isfinite(tensor).all():
                raise ValueError(f"invalid FP32 checkpoint reference for {name}")
            path = out / f"{name}.reference.f32"
            tensor.contiguous().numpy().astype("<f4", copy=False).tofile(path)
            checks[name] = dict(shape=list(tensor.shape), sha256=file_hash(path), l2_norm=tensor.norm().item())
        record = dict(scope="CPU checkpoint FP32 reference", revision=REVISION, grid=grid,
                      hidden_sha256=summary["hidden_sha256"], weight_sha256=prov["subset_sha256"], outputs=checks)
        (out / "checkpoint_reference.json").write_text(json.dumps(record, indent=2))
        return

    def save():
        temp = out / "summary.tmp"
        temp.write_text(json.dumps(summary, indent=2))
        temp.replace(out / "summary.json")

    save()
    try:
        g = Graph(out)
        x = g.constant("post_embedding", bf16_bits(hidden.numpy()), "bf16")
        attn = build_attention(g, x, store, cfg, src, grid, tile)
        result = attn
        if args.stage == "block":
            from minimax_h3_visual_block_ffn import VisualBlockFFN
            ffn = VisualBlockFFN(store, cfg, tile)
            result = ffn.append(g, attn)
        g.save([result], projection_consumer_overlap=True)
        if args.emit_graph_only:
            summary.update(status="prepared", logical_nodes=len(g.nodes))
            return
        runtime = execute_graph(args.build, args.target, out, "H3 Visual VAE decoder block 0 " + args.stage,
                                progress=True, connected=True, direct_compile=True, compile_only=args.compile_only)
        if args.compile_only:
            summary.update(compiled_report(args.build, out, connected=True, input_plan=True))
            return
        summary["runtime"] = runtime
        summary["compute_utilization"] = record_h3_utilization(out, target, runtime, g.nodes)
        from runtime_compute_idle import measure
        summary["idle_analysis"] = measure(out, out, runtime)
        raw = np.fromfile(out / "actual.0.bin", "<u2")
        actual = (raw.astype("<u4") << 16).view("<f4").reshape(hidden.shape)
        if not np.isfinite(actual).all():
            raise ValueError("non-finite block output")
        plan = json.loads((out / "graph_plan.json").read_bytes())
        for name, hw in (("hardware_order_w8", True), ("checkpoint_fp32", False)):
            a = reference_attention(hidden, store, cfg, src, grid, plan, tile, hardware=hw)
            ref = (ffn.reference(a, plan, hardware=hw) if args.stage == "block" else a).contiguous().numpy()
            summary[name] = {k: compare(actual[r].ravel(), ref[r].ravel(), summary["rtol"], summary["atol"])
                             for k, r in (("all", slice(None)), ("video", slice(None,-5)),
                                          ("register", slice(-5,-1)), ("cls", slice(-1,None)))}
        if any(v["outside_tolerance"] or v["relative_l2"] > summary["limit_relative_l2"]
               for v in summary["hardware_order_w8"].values()):
            raise ValueError("decoder block output exceeds hardware-order W8 tolerances")
        summary["status"] = "passed"
    except Exception as e:
        summary.update(status="failed", error=str(e))
        raise
    finally:
        save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("attention","block"), default="block")
    p.add_argument("--grid", nargs=3, type=int, default=[4,16,16], metavar=("T","H","W"))
    p.add_argument("--hidden", type=Path, help="explicit BF16 boundary file (defaults to accepted input boundary)")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    p.add_argument("--build", type=Path, default=ROOT / "build-max")
    p.add_argument("--out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--emit-graph-only", action="store_true")
    mode.add_argument("--compile-only", action="store_true")
    mode.add_argument("--checkpoint-reference-only", action="store_true")
    args = p.parse_args()
    if min(args.grid) < 1:
        p.error("positive grid extents required")
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(args)
