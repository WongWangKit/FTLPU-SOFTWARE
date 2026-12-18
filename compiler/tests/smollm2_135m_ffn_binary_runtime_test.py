"""Check the full sparse FFN fixture via the native C2C session runner."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from native_ffn_device_test import bf16


def inputs(work, m, k, h):
    # Match compiled_smollm2_135m_ffn_runtime_test.cpp, including BF16 rounding.
    cols = np.arange(k)
    idx = np.arange(h)
    x = ((np.arange(m)[:, None] * 7 + cols * 5) % 17 - 8).astype("<f4") / 16
    gate = np.zeros((k, h), dtype=np.int8)
    up = np.zeros_like(gate)
    down = np.zeros((h, k), dtype=np.int8)
    g, u = (idx * 7 + 1) % k, (idx * 11 + 3) % k
    gate[g, idx] = np.where(idx & 1, -1, 1)
    up[u, idx] = np.where(idx & 2, -1, 1)
    a = (cols * 5 + 17) % h
    b = (a + 37) % h
    down[a, cols], down[b, cols] = 1, -1
    paths = []
    for index, data in enumerate(((x.view("<u4") >> 16).astype("<u2"), gate, up, down)):
        path = work / f"input{index}.bin"
        data.tofile(path)
        paths.append(str(path.resolve()))
    (work / "inputs.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    gate_values, up_values = x[:, g] * gate[g, idx], x[:, u] * up[u, idx]
    hidden = bf16(gate_values / (1 + np.exp(-gate_values)) * up_values)
    return bf16(hidden[:, a] - hidden[:, b])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compile", "runner", "input", "output-dir", "target-config"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--raw-macro", action="store_true")
    args = parser.parse_args()
    work = args.output_dir
    work.mkdir(parents=True, exist_ok=True)
    binary = work / "ffn.ftlpu"
    command = [args.compile, "--input", args.input, "--output", binary, "--verify-icu-issues",
               "--target-config", args.target_config, "--mxm-execution", "ws"]
    if args.raw_macro:
        command += ["--icu-compression", "raw-macro"]
    subprocess.run(command, check=True)
    plan = json.loads(Path(str(binary) + ".resource_plan.json").read_text())
    assert plan["strategy"] == "native_paged_ffn" and plan["native_blocks"] > 1, plan
    source = args.input.read_text(encoding="utf-8")
    shape = re.search(r"tensor<(\d+)x(\d+)xbf16>, %arg1: tensor<\2x(\d+)xi8>", source)
    assert shape, source
    expected = inputs(work, *map(int, shape.groups()))
    result = subprocess.run([args.runner, binary, work / "inputs.txt", work / "output"],
                            text=True, stdout=subprocess.PIPE, check=True)
    print(result.stdout)
    stats = dict(token.split("=", 1) for token in result.stdout.split() if "=" in token)
    assert int(stats["execution_epochs"]) == plan["native_blocks"]
    assert int(stats["host_operations"]) == 0 and int(stats["weight_page_prefetches"]) > 0
    bits = np.fromfile(work / "output.0.bin", dtype="<u2").astype("<u4")
    actual = (bits << 16).view("<f4").reshape(expected.shape)
    assert np.isfinite(actual).all() and np.count_nonzero(actual) > 0
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.004)
    print(f"checked {actual.size} outputs, max error {np.max(np.abs(actual - expected))}")


if __name__ == "__main__":
    main()
