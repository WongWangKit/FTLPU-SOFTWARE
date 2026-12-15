"""Exercise wide RMSNorm fed by two planar producers within one FIFO window."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from wan_pre_ffn_test import Graph, ROOT, bf16_bits, compare, execute_graph, normalized


def main(build, target, out, gain_dtype):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(target.read_text(encoding="utf-8-sig"))
    word = cfg["topology"]["lanes_per_tile"] * cfg["topology"]["tiles_per_slice"]
    rows, cols = 17, 2 * word + 13
    rng = np.random.default_rng(17)
    raw = bf16_bits(rng.normal(size=(rows, cols)).astype("float32"))
    gain = rng.uniform(0.5, 1.5, size=cols).astype("float32")
    graph = Graph(out)
    parts = []
    for begin, end in ((0, 6), (6, rows)):
        x = graph.constant(f"input{begin}", raw[begin:end], "bf16")
        result = graph.op(f"double{begin}", "vector_alu", [x, x],
                          'kind="add",use_immediate=false,immediate=0.0:f32,reduce=false,ftlpu.vector_require_fp32',
                          x["shape"], "bf16")
        parts.append(dict(node=result["node"], output=0, indices=list(range((end-begin)*cols)),
                          positions=list(range(begin*cols, end*cols))))
    view = dict(shape=[rows, cols], dtype="bf16", segments=parts)
    if gain_dtype == "bf16":
        bits = bf16_bits(gain)
        gain = (bits.astype("<u4") << 16).view("<f4")
        gamma = graph.constant("gamma", bits, "bf16")
    else:
        gamma = graph.constant("gamma", gain, "f32")
    y = graph.op("norm", "rms_norm", [view, gamma], "axis=-1:i64,epsilon=1.0e-5:f32", view["shape"], gain_dtype)
    graph.save([y])
    runtime = execute_graph(build, target, out, "Planar RMSNorm across producer rows")
    plan = json.loads((out / "graph_plan.json").read_bytes())
    row_groups = [node["name"] for node in plan["nodes"] if node["name"].startswith("norm.token")]
    if row_groups != ["norm.token0", "norm.token6"]:
        raise AssertionError(f"RMSNorm must respect both producer row ranges: {row_groups}")
    # Even the pointwise producers before the first SXM operation use paired
    # control channels. Physical ALUs C8..C15 mirror C0..C7 in hardware.
    commands = (out / "command.mlir").read_text()
    queues = sorted({int(q) for q in re.findall(r"ftlpu\.command\.vxm[^\n]*?queue = (\d+) :", commands)})
    if not queues or queues[-1] >= 8:
        raise AssertionError(f"invalid compact VXM control queues: {queues}")
    doubled = (raw.astype("<u4") << 16).view("<f4") * np.float32(2)
    reference = normalized(doubled, gain, 1e-5, word)
    if gain_dtype == "bf16":
        reference = (bf16_bits(reference).astype("<u4") << 16).view("<f4")
        actual = (np.fromfile(out / "actual.0.bin", "<u2").astype("<u4") << 16).view("<f4")
    else:
        actual = np.fromfile(out / "actual.0.bin", "<f4")
    actual = actual.reshape(reference.shape)
    report = compare(actual.ravel(), reference.ravel(), 0.008, 2e-5)
    if not np.isfinite(actual).all() or report["outside_tolerance"] or report["relative_l2"] > 0.001:
        raise ValueError(report)
    record = dict(status="passed", input_shape=[rows, cols], dtype=gain_dtype, owner_row_groups=row_groups,
                  compact_vxm_queues=queues, numerical=report, runtime=runtime)
    (out / "summary.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build-max")
    parser.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    parser.add_argument("--out", type=Path, default=ROOT / "build-max/grid_rmsnorm_row_owners")
    parser.add_argument("--gain-dtype", choices=("bf16", "f32"), default="f32")
    args = parser.parse_args()
    main(args.build, args.target, args.out, args.gain_dtype)
