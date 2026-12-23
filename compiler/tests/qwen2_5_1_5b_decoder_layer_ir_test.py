#!/usr/bin/env python3
"""Lowers a Qwen2.5-1.5B decoder layer through the public FTLPU IRs."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path


def lower(tool: Path, target: Path, source: Path, output: Path,
          pipeline: str, weight_bank: int | None,
          mxm_execution: str, kv_cache_capacity: int) -> str:
    command = [
        str(tool), "--input", str(source), "--output", str(output),
        "--pipeline", pipeline, "--mxm-execution", mxm_execution,
        "--ffn-schedule", "tail", "--target-config", str(target),
        "--projection-rope-overlap", "on", "--icu-compression", "raw-macro",
    ]
    if kv_cache_capacity:
        command += ["--kv-cache-capacity", str(kv_cache_capacity)]
    if weight_bank is not None:
        command += ["--weight-bank", str(weight_bank)]
    subprocess.run(command, check=True)
    return output.read_text(encoding="utf-8")


def require(text: str, markers: tuple[str, ...], layer: str) -> None:
    missing = [marker for marker in markers if marker not in text]
    if missing:
        raise AssertionError(f"{layer} IR is missing {missing}")


def parse_placement(body: str) -> dict[str, object]:
    def integer(name: str) -> int:
        match = re.search(rf"\b{name} = (-?\d+) : i64", body)
        if not match:
            raise AssertionError(f"placement is missing {name}: {body}")
        return int(match.group(1))

    kind = re.search(r'\bkind = "([^"]+)"', body)
    slices = re.search(r"\bslices = \[([^\]]*)\]", body)
    if not kind or not slices:
        raise AssertionError(f"malformed placement: {body}")
    return {
        "bank": integer("bank"),
        "base": integer("base_row"),
        "count": integer("instruction_count"),
        "kind": kind.group(1),
        "slices": tuple(int(value) for value in re.findall(r"\d+", slices.group(1))),
    }


def find_dictionary(text: str, name: str) -> str:
    match = re.search(rf"\b{re.escape(name)} = \{{", text)
    if not match:
        raise AssertionError(f"IR has no {name} dictionary")
    begin = match.end() - 1
    depth = 0
    for index in range(begin, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[begin + 1:index]
    raise AssertionError(f"unterminated {name} dictionary")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weight-bank", type=int)
    parser.add_argument("--mxm-execution", choices=("ws",),
                        default="ws")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--kv-cache-capacity", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.input, args.output_dir / "decoder_layer.kernel.mlir")

    kernel_source = args.input.read_text(encoding="utf-8")
    require(kernel_source, (
        f"tensor<{args.seq_len}x1536xbf16>", "tensor<1536x8960xi8>",
        "tensor<8960x1536xi8>",
        f"tensor<{args.seq_len}x12x128xbf16>",
        f"tensor<{args.seq_len}x2x128xbf16>", "theta =", "epsilon =", "causal = true",
    ), "Kernel")
    if kernel_source.count("ftlpu.kernel.bias_add") != 3:
        raise AssertionError("expected all three QKV bias additions")

    kernel = lower(args.tool, args.target_config, args.input,
                   args.output_dir / "decoder_layer.kernel.mlir",
                   "ftlpu-verify-kernel", args.weight_bank,
                   args.mxm_execution, args.kv_cache_capacity)
    require(kernel, (
        "ftlpu.kernel.rms_norm", "ftlpu.kernel.rope",
        "ftlpu.kernel.softmax", "ftlpu.kernel.batch_matmul",
        "ftlpu.kernel.swish", "ftlpu.kernel.bias_add",
        "head_dim = 128 : i64",
        "query_heads = 12 : i64", "kv_heads = 2 : i64",
        "theta = 1.000000e+06 : f32", "n = 8960 : i64",
    ), "Kernel")

    tensor = lower(args.tool, args.target_config, args.input,
                   args.output_dir / "decoder_layer.tensor.mlir",
                   "ftlpu-kernel-to-tensor", args.weight_bank,
                   args.mxm_execution, args.kv_cache_capacity)
    require(tensor, ("ftlpu.bound_nmx2_attention", "ftlpu.nmx2_weight_bank",
                     "mxm_streams =", "k_tiles_per_page ="), "Tensor")
    if args.weight_bank is not None:
        assert f"ftlpu.nmx2_weight_bank = {args.weight_bank} : i64" in tensor
    stream = lower(args.tool, args.target_config, args.input,
                   args.output_dir / "decoder_layer.stream.mlir",
                   "ftlpu-kernel-to-stream", args.weight_bank,
                   args.mxm_execution, args.kv_cache_capacity)
    require(stream, (
        'implementation = "resident_attention"', "ftlpu.stream.region",
        "dim = 128 : i64", "heads = 12 : i64", "kv_heads = 2 : i64",
        "theta = 1.000000e+06 : f32", "bias = array<i32: 6, 7, 8>",
        "weights = array<i64: 2, 3, 4, 5, 10, 11, 12>",
        "pre_gamma = 1 : i64", "post_gamma = 9 : i64",
        f"capacity = {args.kv_cache_capacity} : i64",
    ), "Stream")
    assert stream.count("mxm_streams =") == 5
    assert stream.count('role = "matmul"') == 4
    for role in ("gate", "up", "down"):
        assert stream.count(f'role = "{role}"') == 1
    assert not re.search(r'ftlpu\.(kernel|tensor|schedule|command)\.', stream)
    src = args.output_dir / "decoder_layer.stream.mlir"
    subprocess.run([args.tool, "--input", src, "--output", src.with_suffix(".verified.mlir"),
                    "--pipeline", "ftlpu-verify-stream", "--target-config", args.target_config], check=True)


if __name__ == "__main__":
    main()
