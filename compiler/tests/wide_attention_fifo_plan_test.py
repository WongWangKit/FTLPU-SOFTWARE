"""Exercise MAX BF16 attention PV -> FIFO planning independently of checkpoint import."""
import argparse
import json
import random
import re
import struct
from pathlib import Path
import subprocess


def operand(name, tokens):
    # Distinct reproducible operands with identical prefixes across tail sizes.
    # Exact multiples of 1/64 in [-1, 1] are representable without rounding.
    # Constant inputs would hide a reversed column sweep or a repeated key.
    rng = random.Random(0xBF16 + ("q", "k", "v").index(name))
    return b"".join(struct.pack("<f", rng.randint(-64, 64) / 64)[2:]
                    for _ in range(tokens * 128))


def check(build, target, root, tokens):
    work = root / f"s{tokens}"
    work.mkdir(parents=True, exist_ok=True)
    ty = f"tensor<1x{tokens}x1x128xbf16>"
    files = []
    for n in ("q", "k", "v"):
        path = work / f"{n}.bf16"
        path.write_bytes(operand(n, tokens))
        files.append(path.as_posix())
    kernel = work / "kernel.mlir"
    kernel.write_text(f"""module {{
  func.func @decoder_layer(%arg0: {ty}, %arg1: {ty}, %arg2: {ty}) -> {ty}
      attributes {{ftlpu.artifact_directory = {json.dumps(work.as_posix())}, ftlpu.logical_inputs = {json.dumps(files)}}} {{
    %0 = ftlpu.kernel.flash_attention %arg0, %arg1, %arg2 {{causal = false, ftlpu.logical_name = "joint", ftlpu.logical_region = 0 : i64, operand_precision = "bf16_qkp", query_position = 0 : i64, scale = 0.0883883461 : f32}} : ({ty}, {ty}, {ty}) -> {ty}
    return %0 : {ty}
  }}
}}
""", encoding="utf-8")
    plan = work / "plan.mlir"
    flags = ["--target-config", target, "--icu-compression", "raw-macro", "--sxm-architecture", "fifo",
             "--mxm-execution", "ws", "--require-resolved-handoffs"]
    opt = build / "compiler" / "ftlpu_opt"
    if opt.with_suffix(".exe").exists():
        opt = opt.with_suffix(".exe")
    with (work / "plan.log").open("wb") as log:
        subprocess.run([opt, "--pipeline", "ftlpu-kernel-to-plan", "--input", kernel,
                        "--output", plan, *flags], stdout=log, stderr=subprocess.STDOUT, check=True)
    # Identify the PV output by SSA value, so an unrelated direct FIFO
    # read on a QK operand cannot satisfy this check.
    ir = plan.read_text(encoding="utf-8")
    products = re.findall(r'^\s*(%\d+) = "ftlpu.plan.buffer".*?producer = "joint\.b0\.h0\.q\d+\.pv"', ir, re.M)
    assert len(products) == (tokens + 319) // 320, products
    for value in products:
        edges = [line for line in ir.splitlines() if f'"ftlpu.plan.handoff"({value})' in line]
        assert len(edges) == 1 and 'kind = "direct_read"' in edges[0], edges
        assert 'contract = "read_fifo_east_words"' in edges[0], edges
    with (work / "bind.log").open("wb") as log:
        subprocess.run([opt, "--pipeline", "ftlpu-plan-to-tensor", "--input", plan,
                        "--kernel-input", kernel, "--output", work / "tensor.mlir", *flags],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"MAX S{tokens} PV -> FIFO Plan and Tensor replay passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for tokens in (8, 319, 320, 321):
        check(args.build_dir, args.target_config, args.output_dir.resolve(), tokens)
