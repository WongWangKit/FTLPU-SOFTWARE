"""End-to-end Qwen-style expert template with no checkpoint dependency."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from qwen3_next_moe_lowering_test import compare, rows


def bf16(values):
    bits = values.astype("<f4").view("<u4")
    return ((bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view("<f4")


def fixture(work, intermediate):
    # Nonuniform routing, a tail row, and a shared expert on every token.
    tokens, experts = 5, 4
    rng = np.random.default_rng(37)
    x = bf16(rng.normal(0, 0.25, (tokens, 32)))
    x[:, :4] = [[4, 3, 2, 1], [1, 2, 4, 3], [4, 2, 3, 1], [2, 3, 4, 1], [4, 2, 1, 3]]
    router = np.eye(experts, 32, dtype="<f4") / 8
    gate_up = bf16(rng.normal(0, 0.0625, (experts + 1, 2 * intermediate, 32)))
    down = bf16(rng.normal(0, 0.0625, (experts + 1, 32, intermediate)))
    shared = bf16(rng.normal(0, 0.0625, 32))
    with (work / "operands.bf16").open("wb") as stream:
        for tensor in (x, router, gate_up[:-1], down[:-1], gate_up[-1], down[-1], shared):
            (tensor.view("<u4") >> 16).astype("<u2").tofile(stream)

    logits = bf16(x @ router.T)
    ids = np.argsort(-logits, axis=1)[:, :2]
    selected = np.take_along_axis(logits, ids, axis=1)
    weights = np.exp(selected - selected.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    shared_weight = 1 / (1 + np.exp(-bf16(x @ shared)))

    def expert(i):
        gate, up = np.split(bf16(x @ gate_up[i].T), 2, axis=1)
        hidden = bf16(gate / (1 + np.exp(-gate)) * up)
        return bf16(hidden @ down[i].T), hidden

    output = shared_weight[:, None] * expert(-1)[0]
    for i in range(experts):
        output += ((ids == i) * weights).sum(axis=1, keepdims=True) * expert(i)[0]
    np.savez(work / "reference.npz", ids=ids, logits=selected, weights=weights,
             shared=shared_weight, experts=experts, output=bf16(output))
    return np.stack([expert(i)[1] for i in range(experts + 1)])


def kernel(intermediate):
    return f"""module {{
  func.func @moe(%x: tensor<5x32xbf16>, %r: tensor<4x32xbf16>, %gu: tensor<4x{2 * intermediate}x32xbf16>,
                 %d: tensor<4x32x{intermediate}xbf16>, %sgu: tensor<{2 * intermediate}x32xbf16>, %sd: tensor<32x{intermediate}xbf16>,
                 %s: tensor<1x32xbf16>) -> tensor<5x32xbf16> {{
    %y = "ftlpu.kernel.moe"(%x, %r, %gu, %d, %sgu, %sd, %s) {{
      k = 2 : i64, score_function = "softmax", group_reduce = "none",
      groups = 1 : i64, top_groups = 1 : i64, choice_bias = false, normalize = true,
      routed_scale = 1.0 : f32, shared_expert = "sigmoid"
    }} : (tensor<5x32xbf16>, tensor<4x32xbf16>, tensor<4x{2 * intermediate}x32xbf16>, tensor<4x32x{intermediate}xbf16>,
         tensor<{2 * intermediate}x32xbf16>, tensor<32x{intermediate}xbf16>, tensor<1x32xbf16>) -> tensor<5x32xbf16>
    return %y : tensor<5x32xbf16>
  }}
}}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--target-config", required=True)
    args = parser.parse_args()
    # Single panel, Store/AccStore/AccOut and a weight segment > 4 KiB.
    for intermediate in (32, 96, 160):
        run_case(args, intermediate)
    # A partial panel or a ninth panel exceeds the template ABI.
    with tempfile.TemporaryDirectory() as tmp:
        for width in (48, 288):
            result = compile_case(args, Path(tmp), width)
            assert result.returncode and "1..8 full 32-column panels" in result.stderr


def compile_case(args, work, intermediate):
    source = work / "moe.mlir"
    source.write_text(kernel(intermediate), encoding="utf-8")
    return subprocess.run([args.compile, "--input-stage", "kernel", "--input", source,
                           "--target-config", args.target_config, "--output", work / "moe.ftlpu"],
                          capture_output=True, text=True)


def run_case(args, intermediate):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        hidden = fixture(work, intermediate)
        result = compile_case(args, work, intermediate)
        assert result.returncode == 0, result.stderr
        binary = work / "moe.ftlpu"
        # Router, East Gate/Up and West Down must all be native images.
        program = binary.read_bytes()
        assert program.count(b"NMX2") == 3 and b"NVX1" in program
        subprocess.run([args.runner, binary, work / "operands.bf16", work], check=True)
        compare(work / "reference.npz", work)
        tasks = rows(work / "tasks.csv")
        assert {int(t["valid_rows"]) for t in tasks} == {1, 2}
        assignments = rows(work / "assignments.csv")
        stats = json.loads((work / "cycles.json").read_text())
        active = len({t["expert"] for t in tasks})
        assert stats["weight_residency_hits"] == len(tasks) - active
        assert stats["weight_c2c_bytes"] == active * (6 * intermediate + 4) * 32
        expected = []
        for task in tasks:
            for i in range(int(task["valid_rows"])):
                record = assignments[int(task["assignment_base"]) + i]
                expected.append(hidden[int(record["expert"]), int(record["token"])])
        bits = np.fromfile(work / "expert_swiglu.bf16", dtype="<u2")
        actual = (bits.astype("<u4") << 16).view("<f4").reshape(-1, intermediate)
        np.testing.assert_allclose(actual, expected, rtol=0.01, atol=1e-6)


if __name__ == "__main__":
    main()
