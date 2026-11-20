"""Compile the same real-weight Qwen FFN with native and Triton selections."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from triton_qwen_projection_experiment import fp32, run, summarize_trace
from import_hf_decoder_layer import bf16, quantize_linear
from import_triton_w8a16 import import_projection, write_manifest
from make_triton_tuning_table import target_config_digest
from qwen3_5_logical_graph import LogicalGraph
from triton_w8a16_kernel import export_ttir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("build-dir", "target-config", "output-dir"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path, help="extracted BF16 checkpoint tensors")
    source.add_argument("--package", type=Path, help="existing Qwen3.5 W8A16 decoder package")
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--block-n", type=int, default=128, choices=(64, 128, 256))
    parser.add_argument("--ffn-schedule", choices=("tail", "fused"), default="tail")
    parser.add_argument("--tune", action="store_true", help="measure all legal Gate/Up output tiles")
    args = parser.parse_args()
    build = args.build_dir.resolve()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    m = args.rows
    weights, scales = {}, {}
    if args.package:
        meta = json.loads((args.package / "metadata.json").read_text())
        provenance = meta["checkpoint_provenance"]
        k, n = meta["hidden_size"], meta["intermediate_size"]
        for role in ("gate_proj", "up_proj", "down_proj"):
            shape = (n, k) if role == "down_proj" else (k, n)
            weights[role] = np.fromfile(args.package / f"{role}.i8.bin", "i1").reshape(shape).T.copy()
            scales[role] = meta["scales"][role]
    else:
        provenance = json.loads((args.weights / "provenance.json").read_text())
        n, k = provenance["tensors"]["gate"]["shape"]
        for role in ("gate", "up", "down"):
            item = provenance["tensors"][role]
            raw = (args.weights / f"{role}.bf16").read_bytes()
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError(f"invalid checkpoint payload for {role}")
            weight = fp32(np.frombuffer(raw, "<u2").reshape(item["shape"]))
            weight, scale = quantize_linear(weight)
            weights[f"{role}_proj"] = weight.T.copy()
            scales[f"{role}_proj"] = scale

    rng = np.random.default_rng(35261027)
    x = rng.normal(size=(m, k)).astype(np.float32)
    x = bf16(x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6))
    graph = LogicalGraph()
    graph_path = graph.write(root / "logical", [graph.ffn(x, weights, scales)])
    ext = ".exe" if sys.platform == "win32" else ""
    graph_compile = build / f"compiler/ftlpu-graph-compile{ext}"
    compiler = build / f"compiler/ftlpu-compile{ext}"
    opt = build / f"compiler/ftlpu_opt{ext}"
    runner = build / f"runtime/compiled_stage_file_runner{ext}"
    target = args.target_config.resolve()

    projections = {role: weights[f"{role}_proj"].astype(np.float32).T
                   * scales[f"{role}_proj"] for role in ("gate", "up", "down")}
    gate, up = x @ projections["gate"], x @ projections["up"]
    reference = (gate * np.exp(-np.logaddexp(0, -gate)) * up) @ projections["down"]

    base = None
    base_digest = None
    records = []
    abi = None
    os.environ["FTLPU_FILE_RUNNER_MODEL_SESSION"] = "1"
    blocks = [bn for bn in (64, 128, 256) if n % bn == 0 and bn // 64 * m <= 128]
    if args.tune and not blocks:
        parser.error("no legal Gate/Up tiles for the LPU32 accumulator")
    for bn in [None, *(blocks if args.tune else [args.block_n])]:
        case = "baseline" if bn is None else f"triton-n{bn}" if args.tune else "triton"
        folder = root / case
        folder.mkdir(exist_ok=True)
        selection = []
        if bn is not None:
            export_dir = folder if args.tune else root
            gate_up = export_dir / "gate-up.ttir"
            export_ttir(gate_up, m, n, k, bn, 32, scales["gate_proj"], scales["up_proj"])
            candidates = [import_projection(gate_up, n // bn)]
            if not args.tune:
                down = root / "down.ttir"
                export_ttir(down, m, k, n, bn, 32, scales["down_proj"])
                candidates.append(import_projection(down, k // bn))
            manifest = export_dir / "triton-kernels.json"
            write_manifest(manifest, candidates)
            selection = ["--triton-kernels", manifest, "--triton-block-n", bn]
        kernel = folder / "ffn.kernel.mlir"
        run([graph_compile, "--input", graph_path, "--output", kernel, "--emit-kernel"],
            folder / "graph.log")
        options = ["--input", kernel, "--mxm-execution", "vector",
                   "--ffn-schedule", args.ffn_schedule, "--target-config", target, *selection]
        levels = ("schedule",) if args.tune and bn is None else () if args.tune else (
            "stream", "schedule", "commands")
        for level in levels:
            run([opt, *options, "--pipeline", f"ftlpu-kernel-to-{level}",
                 "--output", folder / f"ffn.{level}.mlir"], folder / f"{level}.log")
        if args.tune and bn is None:
            schedule_text = (folder / "ffn.schedule.mlir").read_text(encoding="utf-8")
            abi = re.search(r'\babi = "(0x[0-9a-f]+)"', schedule_text)[1]
            if abi != "0x6da0d63737d8ff23":
                raise ValueError("this sweep uses LPU32 accumulator and layout constraints")
        binary = folder / "ffn.ftlpu"
        run([compiler, *options, "--input-stage", "kernel", "--output", binary],
            folder / "compile.log")
        trace = folder / "execution.csv"
        stdout = run([runner, binary, folder / "inputs.txt", folder / "result", trace],
                     folder / "run.log")
        if "host_operations=0" not in stdout:
            raise AssertionError("FFN execution did not report an on-device result")
        actual_bits = np.fromfile(folder / "result.0.bin", dtype="<u2").reshape(m, k)
        actual = fp32(actual_bits)
        difference = actual - reference
        nrmse = float(np.linalg.norm(difference) / np.linalg.norm(reference))
        worst = float(np.max(np.linalg.norm(difference, axis=1) / np.linalg.norm(reference, axis=1)))
        if not np.isfinite(actual).all() or nrmse >= .03 or worst >= .04:
            raise AssertionError(f"{case}: NRMSE={nrmse} worst={worst}")
        if base is None:
            base = actual_bits
            base_digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        image_digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        if bn is not None and image_digest == base_digest and not args.tune:
            raise AssertionError("Triton selection did not change the FFN instruction image")
        with trace.open(encoding="utf-8", newline="") as stream:
            events = list(csv.DictReader(stream))
        end = max(int(e["end"]) + (int(e["inner_count"]) - 1) * int(e["inner_interval"])
                  + (int(e["outer_count"]) - 1) * int(e["outer_interval"]) for e in events)
        invocations = [int(e["end"]) - int(e["start"]) for e in events
                       if e["resource"] == "Session.Invocation"]
        if len(invocations) != 1:
            raise AssertionError(f"{case}: expected exactly one FFN invocation interval")
        mismatches = int(np.count_nonzero(actual_bits != base))
        if args.tune and mismatches:
            raise AssertionError(f"{case}: BF16 differs from the FTLPU baseline")
        records.append(dict(case=case, block_n=bn, runtime=stdout.strip(), nrmse=nrmse,
            worst_request_nrmse=worst, trace_cycles=end, instruction_image_bytes=binary.stat().st_size,
            invocation_cycles=invocations[0], mismatches_from_baseline=mismatches, **summarize_trace(trace)))
        (root / "summary.json").write_text(json.dumps(dict(
            checkpoint=provenance, rows=m, block_n=None if args.tune else args.block_n,
            ffn_schedule=args.ffn_schedule,
            runs=records), indent=2) + "\n")
        print(f"{case}: invocation_cycles={invocations[0]} NRMSE={nrmse:.6g}", flush=True)
    if args.tune:
        (root / "tuning.json").write_text(json.dumps(dict(role="ffn_gate_up", target_abi=abi,
            target_config_sha256=target_config_digest(target),
            ffn_schedule=args.ffn_schedule, shape_mnk=[m, n, k], output_n=k,
            checkpoint=provenance, runs=records), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
