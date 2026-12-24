"""Probe a real BF16 Qwen4 hyper-connection projection on synthetic BF16 inputs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from lpu32_trace_utilization import measure_model_compute
from run_fx_device import Scores, run_device


REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
SHA256 = {
    32: "38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24",
    33: "2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e",
}
PROJECTIONS = {
    "hc-up": ("0.attn_hyper_connection.input_mix_weight_up", 33, 32, 256, 8192),
    "hc-down": ("0.attn_hyper_connection.input_mix_weight_down", 32, 32, 8192, 256),
    "qsa-index": ("3.self_attn.indexer.index_qk_proj", 32, 4, 2048, 640),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_weights(root, count, weight, shard_id, k, channels):
    index = json.loads((root/"model.safetensors.index.json").read_bytes())
    path = root/f"model-{shard_id:05d}-of-00033.safetensors"
    if index["weight_map"][weight] != path.name or digest(path) != SHA256[shard_id]:
        raise ValueError("Expected the pinned official Qwen4 shard")
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))[weight]
        start, end = header["data_offsets"]
        if header["dtype"] != "BF16" or header["shape"] != [channels, k] or end-start != channels*k*2:
            raise ValueError("Unexpected BF16 projection storage")
        f.seek(8+n+start)
        return np.frombuffer(f.read(count*k*2), dtype="<u2").reshape(count, k)


def projection_metrics(out, target, shape):
    """Use the last invocation end, including repeated launches in compressed traces."""
    ready = download = 0
    with (out / "runtime.pipeline.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["resource"] not in ("Session.Invocation", "C2C.HostOutput"):
                continue
            end = int(row["end"]) + sum((int(row[k+"_count"])-1)*int(row[k+"_interval"])
                                         for k in ("inner", "outer"))
            if row["resource"] == "Session.Invocation":
                ready = max(ready, end)
            else:
                download = max(download, end)
    if not ready or download < ready:
        raise ValueError("Incomplete invocation or diagnostic download in runtime trace")
    topo = target["topology"]
    width = topo["tiles_per_slice"] * topo["lanes_per_tile"]
    m, k, n = shape
    usage = measure_model_compute(out, ready, target["throughput"]["mxms_per_hemisphere"],
                                  width*width, {"projection": m*k*n}, vxm_slots=target["vxm"]["alus"])
    usage["diagnostic_readback_cycles"] = download-ready
    for name in ("input_to_output_ready", "compute_window"):
        window = usage[name]
        window["useful_mac"] = m*k*n / (usage["mxm_count"] * width*width * window["cycles"])
    return usage


def verify_execution(out, info, expected, target):
    m, _, n = info["shape"]
    blocks = json.loads((out/"execution.json").read_bytes())["native_blocks"]
    info.update(host_operations=0, sxm_architecture="fifo", weight_pages=blocks)
    info["stage"] = "compare"
    actual = np.fromfile(out/"actual.0.bin", dtype="<f4").reshape(m,n)
    info.update(max_abs=float(np.max(np.abs(actual-expected))),
                mismatches=int(np.count_nonzero(actual!=expected)))
    np.testing.assert_array_equal(actual,expected)
    info["stage"] = "metrics"
    info["compute_utilization"] = projection_metrics(out, target, info["shape"])
    (out/"fu_utilization.json").write_text(json.dumps(info["compute_utilization"], indent=2)+"\n",
                                           encoding="utf8")
    info.update(status="passed", stage="verified", exact_fp32=m*n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("build-dir", "model-dir", "target-config", "output-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--projection", choices=PROJECTIONS, default="hc-up")
    p.add_argument("--outputs", type=int, choices=(256, 8192))
    a = p.parse_args()
    if a.outputs is not None and a.projection != "hc-up":
        p.error("--outputs applies only to hc-up")
    target = json.loads(a.target_config.read_bytes())
    if target.get("sxm", {}).get("transpose_architecture") != "fifo":
        p.error("FIFO target required")
    out = a.output_dir.resolve()
    if out.exists():
        raise FileExistsError(out)
    ext = ".exe" if os.name == "nt" else ""
    tools = [a.build_dir.resolve()/(s+ext) for s in
             ("compiler/ftlpu_opt", "compiler/ftlpu-compile", "runtime/compiled_stage_file_runner", "runtime/ftlpu_icu_program_export")]
    key, shard_id, m, k, channels = PROJECTIONS[a.projection]
    weight = f"model.language_model.layers.{key}.weight"
    n = (a.outputs or 256) if a.projection == "hc-up" else channels
    w = load_weights(a.model_dir, n, weight, shard_id, k, channels)
    # Two signed nonzeros per row. The reference uses a single FP32
    # subtraction, independent of the physical dot reduction tree.
    rows = np.arange(m)
    left, right = (rows*11) % k, (rows*11+133) % k
    if a.projection != "hc-up":
        # Exercise the first and last K panels of every reduction.
        right = k - 1 - left
    x = np.zeros((m, k), dtype="<u2")
    x[rows,left], x[rows,right] = 0x3f80, 0xbf80
    values = (w.astype("<u4") << 16).view("<f4")
    expected = values[:,left].T - values[:,right].T
    if not np.isfinite(expected).all():
        raise ValueError("Non-finite projection reference")
    info = dict(status="failed", command=[sys.executable,*sys.argv], revision=REVISION,
                projection=a.projection, weight=weight, shard_sha256=SHA256[shard_id], shape=[m,k,n], raw_macro=True,
                scope=f"{key}, output channels [0,{n}), synthetic sparse inputs. No gates or state.",
                target_sha256=digest(a.target_config), tools={t.name:digest(t) for t in tools})
    try:
        info["stage"] = "device"
        inputs = tuple(torch.from_numpy(t.copy()).view(torch.bfloat16) for t in (x, w))
        run_device(Scores(), inputs, build=a.build_dir, target=a.target_config, out=out)
        expected.tofile(out/"expected.bin")
        if b"NMX2" not in (out/"program.ftlpu").read_bytes():
            raise RuntimeError("Missing native MXM program")
        verify_execution(out, info, expected, target)
    finally:
        if out.is_dir():
            (out/"summary.json").write_text(json.dumps(info,indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
