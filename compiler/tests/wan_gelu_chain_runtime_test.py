"""Exercise the Wan GELU lowering and verify its BF16 output bits on the CModel."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wan_pre_ffn_test import Graph, hardware_gelu
from wan_qkv_runtime_test import ROOT, bf16_bits, execute_graph


def run(build, target, out, case):
    if case == "tail":
        # One full MAX word and one trailing channel on each row.
        bits = bf16_bits(torch.linspace(-16, 16, 3 * 321).reshape(3, 321).numpy())
    else:
        bits = np.arange(65536, dtype=np.uint16)
        bits = bits[(bits & 0x7f80) != 0x7f80].reshape(204, 320)
    x = (bits.astype(np.uint32) << 16).view(np.float32)
    with np.errstate(over="ignore", under="ignore"):
        expected = bf16_bits(hardware_gelu(torch.from_numpy(x)).numpy())

    out.mkdir(parents=True, exist_ok=True)
    graph = Graph(out)
    arg = graph.constant("x", bits, "bf16")
    result = graph.op("activation", "vector_alu", [arg, arg],
                      'kind="gelu_tanh",use_immediate=true,immediate=0.0:f32,reduce=false',
                      list(bits.shape), "bf16")
    graph.save([result])
    runtime = execute_graph(build, target, out, f"Wan GELU, {case}")
    actual = np.fromfile(out / "actual.0.bin", "<u2").reshape(bits.shape)
    mismatch = actual != expected
    summary = dict(case=case, shape=list(bits.shape), elements=bits.size,
                   mismatches=int(mismatch.sum()), runtime=runtime)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if mismatch.any():
        index = tuple(np.argwhere(mismatch)[0])
        raise AssertionError(f"GELU input {bits[index]:04x}: expected {expected[index]:04x}, got {actual[index]:04x}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build-max")
    parser.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=("finite-bf16", "tail"), default="finite-bf16")
    args = parser.parse_args()
    run(args.build, args.target, args.out.resolve(), args.case)
