"""Dispatch a compiled MINI image bundle. NumPy handles layout and buffer transfers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import threading

import numpy as np


def bf16(x):
    """Round at the BF16 input binding (round-to-nearest, ties-to-even)."""
    bits = np.asarray(x, dtype="<f4").view("<u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def planes(data):
    data = np.ascontiguousarray(data)
    size = data.dtype.itemsize
    return data.view("u1").reshape(-1, size).T.copy().tobytes()


def unpack(data):
    return np.frombuffer(data, "u1").reshape(4, -1).T.copy().view("<f4").ravel()


class Workers:
    def __init__(self, exe, jobs):
        self.exe = exe
        self.pool = ThreadPoolExecutor(max_workers=jobs)
        self.local = threading.local()
        self.live = set()
        self.lock = threading.Lock()

    def invoke(self, image, data, size):
        slot = getattr(self.local, "slot", None)
        if slot is None or slot[0] != image:
            if slot:
                self.close(slot[1])
            proc = subprocess.Popen(
                [self.exe, image], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
            with self.lock:
                self.live.add(proc)
            self.local.slot = (image, proc)
        proc = self.local.slot[1]
        proc.stdin.write(data)
        proc.stdin.flush()
        out = proc.stdout.read(size)
        if len(out) != size:
            raise RuntimeError(
                f"tile runner failed for {image.name}, returned {len(out)}/{size} bytes"
            )
        return unpack(out)

    def close(self, proc):
        proc.stdin.close()
        proc.stdout.close()
        code = proc.wait()
        with self.lock:
            self.live.discard(proc)
        if code:
            raise RuntimeError(f"tile runner exited with {code}")

    def shutdown(self, failed=False):
        self.pool.shutdown(cancel_futures=failed)
        for proc in list(self.live):
            try:
                self.close(proc)
            except (RuntimeError, BrokenPipeError):
                if not failed:
                    raise


def dispatch(node, args, folder, workers):
    kernel, tile = folder / node["kernel"], node["tile"]
    shape = node["shape"]
    out = np.empty(shape, dtype="<f4")
    if node["op"] == "vxm":
        total = out.size

        def task(index):
            start = index * tile
            count = min(tile, total - start)
            inputs = [
                planes(np.pad(x.flat[start : start + count], (0, tile - count)))
                for x in args
            ]
            out.flat[start : start + count] = workers.invoke(
                kernel, b"".join(inputs) * 2, tile * 4
            )[:count]

    else:
        x, w = args
        n, c, kh, kw = w.shape
        k = c * kh * kw
        ks, ns = (k + 7) // 8, (n + 7) // 8
        top, bottom, left, right = node["padding"]
        sy, sx = node["stride"]
        padded = np.pad(x[0], ((0, 0), (top, bottom), (left, right)))
        windows = np.lib.stride_tricks.sliding_window_view(
            padded, (kh, kw), axis=(1, 2)
        )
        total = shape[2] * shape[3]
        weights = np.zeros((ns * 8, ks * 8), "<u2")
        weights[:n, :k] = bf16(w.reshape(n, k))
        weights = weights.reshape(ns, 8, ks, 8).transpose(0, 2, 1, 3)
        weight_bytes = b"".join(planes(weights[:, :, ch, :]) for ch in range(8))
        dst = out.reshape(n, total)

        def task(index):
            start = index * tile
            idx = np.arange(start, min(start + tile, total))
            patch = windows[:, idx // shape[3] * sy, idx % shape[3] * sx].transpose(
                1, 0, 2, 3
            )
            activation = np.zeros((tile, ks * 8), "<u2")
            activation[: len(idx), :k] = bf16(patch.reshape(len(idx), k))
            packed = planes(activation.reshape(tile, ks, 8).transpose(1, 0, 2))
            result = workers.invoke(kernel, weight_bytes + packed, ns * tile * 8 * 4)
            dst[:, start : start + len(idx)] = (
                result.reshape(ns, tile, 8)
                .transpose(0, 2, 1)
                .reshape(ns * 8, tile)[:n, : len(idx)]
            )

    if (total + tile - 1) // tile != node["dispatches"]:
        raise ValueError("inconsistent dispatch count in image bundle")
    for _ in workers.pool.map(task, range(node["dispatches"])):
        pass
    return out


def run(bundle, inputs, runner, jobs):
    manifest = json.loads((bundle / "program.json").read_text())
    if manifest["format"] != "ftlpu.mini-image.v1":
        raise ValueError("unrecognized image program")
    values = {}
    nodes = manifest["nodes"]
    last = {v: i for i, n in enumerate(nodes) for v in n.get("args", [])}
    last[manifest["output"]] = len(nodes)
    workers = Workers(runner, jobs)
    try:
        for i, node in enumerate(nodes):
            op, shape = node["op"], tuple(node["shape"])
            args = [values[key] for key in node.get("args", [])]
            if op == "input":
                value = np.load(inputs[node["index"]], allow_pickle=False)
                if value.shape != shape or value.dtype != np.float32:
                    raise ValueError(
                        f"input binding {node['index']} expects {shape}, FP32"
                    )
            elif op == "constant":
                if "splat" in node:
                    value = np.broadcast_to(np.float32(node["splat"]), shape)
                else:
                    value = np.fromfile(bundle / node["file"], "<f4").reshape(shape)
            elif op == "reshape":
                value = args[0].reshape(shape)
            elif op == "broadcast":
                source = [1] * len(shape)
                for axis, d in zip(node["dims"], args[0].shape):
                    source[axis] = d
                value = np.broadcast_to(args[0].reshape(source), shape)
            elif op == "transpose":
                value = args[0].transpose(node["dims"])
            elif op == "concatenate":
                value = np.concatenate(args, axis=node["axis"])
            elif op in ("mxm", "vxm"):
                print(
                    f"{i}/{len(nodes)} {op} {shape} {node['dispatches']} tiles",
                    flush=True,
                )
                value = dispatch(node, args, bundle, workers)
            else:
                raise ValueError(f"unsupported compiled instruction {op}")
            values[i] = value
            for key in set(node.get("args", [])):
                if last[key] == i:
                    del values[key]
    except BaseException:
        workers.shutdown(failed=True)
        raise
    else:
        workers.shutdown()
        return values[manifest["output"]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--compare", type=Path)
    opts = p.parse_args()
    result = run(opts.bundle, opts.inputs, opts.runner, opts.jobs)
    np.save(opts.output, result, allow_pickle=False)
    if opts.compare:
        ref = np.load(opts.compare, allow_pickle=False)
        if result.shape != ref.shape or not np.isfinite(result).all():
            raise ValueError("invalid output shape or non-finite output")
        error = result.astype("f8") - ref
        rmse = float(np.sqrt(np.mean(error**2)))
        report = dict(
            shape=list(result.shape),
            mean_abs_error=float(np.abs(error).mean()),
            max_abs_error=float(np.abs(error).max()),
            rmse=rmse,
            psnr_vs_fp32_db=float(-20 * np.log10(rmse)) if rmse else None,
        )
        opts.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        print(report)
