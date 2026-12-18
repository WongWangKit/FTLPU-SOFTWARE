"""Measure Triton V tiling against native FTLPU on a complete paged Attention."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from triton_qwen_projection_experiment import (
    bf16, bf16_bits, export_ttir, fp32, import_projection, run, summarize_trace, write_manifest,
)
from make_triton_tuning_table import score, target_config_digest, write_json


COMPILER = Path(__file__).resolve().parents[1]
M, H, Q_HEADS, KV_HEADS, D = 32, 1536, 12, 2, 128
N = KV_HEADS * D
BLOCKS = (64, 128, 256)


def attention_fixture(root):
    decoder = (COMPILER / "examples/qwen2_5_1_5b_decoder_layer/decoder_layer_seq32.kernel.mlir")
    source = decoder.read_text(encoding="utf-8")
    # Keep the input norm and attention, ending at the output projection
    # immediately before the first residual addition.
    signature, body = source.split("\n", 2)[1:]
    signature = signature[:signature.index(", %arg9:")] + signature[signature.index(") ->"):]
    body, residual = body.split("ftlpu.kernel.elementwise", 1)
    result = re.match(r"\s*%arg0, (%\d+)", residual)[1]
    source = "module {\n" + signature + "\n" + body.rsplit("\n", 1)[0] + "\n"
    source += f"    return {result} : tensor<{M}x{H}xbf16>\n  }}\n}}\n"
    (root / "attention.kernel.mlir").write_text(source, encoding="utf-8")

    rng = np.random.default_rng(161020)
    x = bf16(rng.normal(0, .3, (M, H)).astype(np.float32))
    gamma = bf16(rng.normal(.125, .005, H).astype(np.float32))
    weights = []
    for cols in (H, N, N, H):
        weight = np.zeros((H, cols), dtype=np.int8)
        for col in range(cols):
            rows = rng.choice(H, 16, replace=False)
            weight[rows, col] = rng.choice([-1, 1], 16)
        weights.append(weight)
    biases = [bf16(rng.normal(0, .02, n).astype(np.float32)) for n in (H, N, N)]
    payloads = [bf16_bits(x), bf16_bits(gamma), *weights, *map(bf16_bits, biases)]
    inputs = []
    for i, data in enumerate(payloads):
        path = root / f"input-{i}.bin"
        data.tofile(path)
        inputs.append(str(path) + ("\t1.0" if 2 <= i <= 5 else ""))
    (root / "inputs.txt").write_text("\n".join(inputs) + "\n", encoding="utf-8")
    return reference(x, gamma, weights, biases)


def reference(x, gamma, weights, biases):
    alpha = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    projections = [bf16(alpha * gamma) @ w.astype(np.float32) + b
                   for w, b in zip(weights, biases)]
    q, k, v = [projected.reshape(M, heads, D)
               for projected, heads in zip(projections, (Q_HEADS, KV_HEADS, KV_HEADS))]
    frequencies = np.arange(0, D, 2, dtype=np.float32) / D
    angle = np.arange(M, dtype=np.float32)[:, None, None] / np.float32(1e6)**frequencies
    cos, sin = np.cos(angle), np.sin(angle)

    def rope(value):
        lo, hi = np.split(value, 2, axis=-1)
        return np.concatenate((lo * cos - hi * sin, hi * cos + lo * sin), axis=-1)

    def gqa(value):
        return np.repeat(value, Q_HEADS // KV_HEADS, axis=1).transpose(1, 0, 2)

    logits = rope(q).transpose(1, 0, 2) @ gqa(rope(k)).transpose(0, 2, 1)
    logits *= np.float32(D**-.5)
    logits = np.where(np.triu(np.ones((M, M), bool), 1), -np.inf, logits)
    probabilities = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    context = (probabilities @ gqa(v)).transpose(1, 0, 2).reshape(M, H)
    return context @ weights[3].astype(np.float32)


def read_schedule(path):
    source = path.read_text(encoding="utf-8")
    value_reads = Counter()
    remaining = Counter()
    for line in source.splitlines():
        if ('ftlpu.schedule.mem_transfer ' in line and 'opcode = "read"' in line
                and "address_binding = 4 : i64," in line):
            value_reads[line.strip()] += 1
        else:
            remaining[line] += 1
    return re.search(r'\babi = "(0x[0-9a-f]+)"', source)[1], value_reads, remaining


def read_command_layout(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    pages = Counter(line.strip() for line in lines if "ftlpu.command.weight_page " in line)
    outputs = Counter(line.strip() for line in lines
                      if "ftlpu.command.binding " in line and 'access = "output"' in line)
    if not pages or not outputs:
        raise AssertionError(f"{path}: missing weight pages or output binding")
    return pages, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("opt", "compile", "runner", "target-config", "output-dir"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    expected = attention_fixture(root)
    source = root / "attention.kernel.mlir"
    common = ["--input", source, "--weight-bank", 1, "--attention-schedule", "fused",
              "--projection-rope-overlap", "off", "--mxm-execution", "vector",
              "--target-config", args.target_config]
    os.environ["FTLPU_FILE_RUNNER_MODEL_SESSION"] = "1"
    records, descriptors, images = [], [], {}
    for bn in (None, *BLOCKS):
        case = f"n{bn}" if bn else "baseline"
        folder = root / case
        folder.mkdir(exist_ok=True)
        flags = []
        if bn:
            ttir = folder / "v.ttir"
            export_ttir(ttir, M, N, H, bn, 32, 1.0)
            projection = import_projection(ttir, N // bn)
            descriptors.append(projection)
            manifest = folder / "triton-kernels.json"
            write_manifest(manifest, [projection])
            flags = ["--triton-kernels", manifest, "--triton-block-n", bn]
        schedule = folder / "attention.schedule.mlir"
        run([args.opt, *common, *flags, "--pipeline", "ftlpu-kernel-to-schedule",
             "--output", schedule], folder / "schedule.log")
        abi, value_reads, remaining = read_schedule(schedule)
        commands = folder / "attention.commands.mlir"
        run([args.opt, *common, *flags, "--pipeline", "ftlpu-kernel-to-commands",
             "--output", commands], folder / "commands.log")
        layout = read_command_layout(commands)
        binary = folder / "attention.ftlpu"
        run([args.compile, *common, *flags, "--output", binary], folder / "compile.log")
        log = (folder / "compile.log").read_text(encoding="utf-8")
        if bn:
            match = re.search(rf' attention_v BLOCK_N={bn} BLOCK_K=32 context=(\S+)', log)
            if not match:
                raise AssertionError(f"{case}: the selected TTIR did not reach V")
            context = match[1]
        images[case] = hashlib.sha256(binary.read_bytes()).hexdigest()
        trace = folder / "execution.csv"
        stdout = run([args.runner, binary, root / "inputs.txt", folder / "result", trace],
                     folder / "run.log")
        if "host_operations=0" not in stdout or not re.search(r'weight_page_prefetches=[1-9]', stdout):
            raise AssertionError(f"{case}: expected paged, on-device Attention")
        bits = np.fromfile(folder / "result.0.bin", dtype="<u2").reshape(M, H)
        actual = fp32(bits)
        nrmse = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
        if not np.isfinite(actual).all() or nrmse >= .03:
            raise AssertionError(f"{case}: CModel Attention NRMSE={nrmse}")
        with trace.open(encoding="utf-8", newline="") as stream:
            invocations = [int(e["end"]) - int(e["start"]) for e in csv.DictReader(stream)
                           if e["resource"] == "Session.Invocation"]
        if len(invocations) != 1 or not value_reads:
            raise AssertionError(f"{case}: missing full invocation or V weight descriptors")
        if not bn:
            baseline_bits, baseline_schedule, baseline_value_reads = bits, remaining, value_reads
            baseline_layout = layout
        elif value_reads != baseline_value_reads:
            raise AssertionError(f"{case}: fragmented the fixture's affine V weight reads")
        mismatches = int(np.count_nonzero(bits != baseline_bits))
        if mismatches or remaining != baseline_schedule or layout != baseline_layout:
            raise AssertionError(f"{case}: changed output bits, paging, layout or non-V schedule")
        records.append(dict(case=case, block_n=bn, runtime=stdout.strip(), nrmse=nrmse,
            invocation_cycles=invocations[0], instruction_image_bytes=binary.stat().st_size,
            image_sha256=images[case], mismatches_from_baseline=mismatches,
            v_weight_read_domains=sum(value_reads.values()), **summarize_trace(trace)))
        print(f"{case}: {invocations[0]} invocation cycles, V read domains="
              f"{sum(value_reads.values())}, NRMSE={nrmse:.6g}", flush=True)

    sweep = root / "tuning.json"
    write_json(sweep, dict(role="attention_v", target_abi=abi,
        target_config_sha256=target_config_digest(args.target_config), shape_mnk=[M, N, H],
        output_n=H, attention_context=context, fixture="qwen2.5-1.5b-attention-synthetic",
        runs=records))
    table, manifest = root / "tuning-table.json", root / "triton-kernels.json"
    run([sys.executable, COMPILER / "tools/make_triton_tuning_table.py",
         "--target-config", args.target_config, "--output", table, "--manifest-output",
         manifest, sweep], root / "publish.log")
    profile = json.loads(table.read_text(encoding="utf-8"))["profiles"][0]
    best = min(profile["candidates"], key=score)
    chosen = f"n{best['block_n']}" if best["cycles"] < profile["baseline_cycles"] else "baseline"
    for name, entries in (("auto", descriptors), ("auto-reversed", descriptors[::-1])):
        write_manifest(manifest, entries)
        image = root / f"{name}.ftlpu"
        run([args.compile, *common, "--triton-kernels", manifest, "--triton-tuning", table,
             "--output", image], root / f"{name}.log")
        log = (root / f"{name}.log").read_text(encoding="utf-8")
        selection = ("no faster measured candidate with matching TTIR" if chosen == "baseline"
                     else f"attention_v BLOCK_N={best['block_n']} BLOCK_K=32")
        if selection not in log:
            raise AssertionError(f"{name}: the compiler did not use the Attention V hot profile")
        if hashlib.sha256(image.read_bytes()).hexdigest() != images[chosen]:
            raise AssertionError(f"{name}: emitted image differs from measured {chosen}")
    write_manifest(manifest, descriptors)
    write_json(root / "selection.json", dict(selected_case=chosen, manifest_order_invariant=True,
                                             image_sha256=images[chosen]))


if __name__ == "__main__":
    main()
