"""Synthetic Qwen3 decoder. TTIR import, Plan replay and device state round trip."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from triton_attention_device_test import COMPILER, bf16, bf16_bits, fixture, run


def prepare(folder):
    from triton_w8a16_kernel import export_ttir
    from import_triton_w8a16 import import_projection, write_manifest
    folder.mkdir(parents=True, exist_ok=True)
    candidates = []
    for m in (1, 32):
        for bn in (64, 128):
            for k, n, up in [(128, 256, None), (128, 128, None), (256, 128, None), (128, 256, 1.)]:
                name = "gate_up" if up else "linear"
                path = folder / f"{name}_{m}_{k}_{n}_{bn}.ttir"
                export_ttir(path, m, n, k, bn, 32, 1., up)
                candidates.append(import_projection(path, n // bn))
    from triton_rope import Rope, export_ttir as export_rope, import_rope
    shape = Rope(32, 2, 128, 2, 0, normalized=True)
    path = folder / "rope_q.ttir"
    export_rope(path, shape)
    candidates.append(import_rope(path, shape))
    write_manifest(folder / "qwen3_kv.json", candidates)



def decode_fixture(prefill, folder, seed=715):
    folder.mkdir(parents=True, exist_ok=True)
    source = (prefill / "kernel.mlir").read_text()
    # Include the flattened query/key norm matrices and both score axes.
    source = re.sub(r"(?<=[<x])32(?=x)", "1", source)
    source = source.replace("tensor<64x128x", "tensor<2x128x").replace("m = 32 :", "m = 1 :")
    (folder / "kernel.mlir").write_text(source)
    inputs = (prefill / "inputs.txt").read_text().splitlines()
    x = bf16_bits(np.random.default_rng(seed).normal(0, .3, (1, 128)))
    x.tofile(folder / "token.bin")
    inputs[0] = str(folder / "token.bin")
    (folder / "inputs.txt").write_text("\n".join(inputs) + "\n")
    return (x.astype(np.uint32) << 16).view(np.float32)


def cached_reference(args):
    x, gamma, wq, wk, wv, wo, qg, kg, post, gate, up, down = args

    def rms(t, g):
        return bf16(t / np.sqrt(np.mean(t*t, axis=-1, keepdims=True)+1e-6)*g)

    pos = np.arange(len(x), dtype=np.float32)[:, None, None]
    angle = pos / (np.float32(1e6)**(np.arange(64, dtype=np.float32)/64))
    cos, sin = bf16(np.cos(angle)), bf16(np.sin(angle))

    def rope(t):
        a, b = np.split(t, 2, axis=-1)
        return bf16(np.concatenate([a*cos-b*sin, b*cos+a*sin], axis=-1))

    z = rms(x, gamma)
    q = rope(rms(bf16(z @ wq).reshape(len(x), 2, 128), qg))
    k = rope(rms(bf16(z @ wk).reshape(len(x), 1, 128), kg))
    v = bf16(z @ wv)
    score = bf16(q.transpose(1, 0, 2) @ k[:, 0].T)/np.sqrt(np.float32(128))
    score[:, np.triu(np.ones((len(x),len(x)), bool), 1)] = -np.inf
    prob = np.exp(score - score.max(axis=-1, keepdims=True))
    prob = bf16(prob / prob.sum(axis=-1, keepdims=True))
    ctx = bf16(prob @ v).transpose(1,0,2).reshape(len(x),-1)
    residual = bf16(x + bf16(ctx @ wo))
    z = rms(residual, post)
    g = z @ gate
    result = bf16(residual + bf16(bf16((g/(1+np.exp(-g))) * (z @ up)) @ down))
    return result, k[:, 0], v



def check_values(folder, arrays, reference, live):
    rows = 1 if live > 32 else 32
    ref = reference[0][live-rows:live]
    raw = np.fromfile(folder / "result.0.bin", "<u2").reshape(ref.shape)
    actual = (raw.astype(np.uint32) << 16).view(np.float32)
    error = np.linalg.norm(actual-ref)/np.linalg.norm(ref)
    assert np.isfinite(actual).all() and error < .03, (folder, error)
    for name, expected in zip(("key", "value"), reference[1:]):
        state = np.fromfile(folder / f"result.state.kv.{name}.bin", "<u2").reshape(64, 128)
        assert np.array_equal(state[:live], bf16_bits(expected[:live])), name
        assert not state[live:].any()
    macs = rows * sum(w.size for w in arrays[1:] if w.ndim == 2) + 2*rows*live*256
    return dict(macs=macs, nrmse=float(error), max_abs=float(np.max(np.abs(actual-ref))),
                live=live, kv_bit_exact=True, image_bytes=(folder / "device.ftlpu").stat().st_size)


def measure(folder, arrays, reference, live):
    sys.path.insert(0, str(COMPILER.parent / "tools"))
    from lpu32_trace_utilization import measure_trace
    metrics = check_values(folder, arrays, reference, live)
    with (folder / "pipeline.csv").open(encoding="utf-8-sig", newline="") as stream:
        events = [r for r in csv.DictReader(stream) if r["resource"].startswith("C2C.State")
                  or r["resource"] == "C2C.HostOutput"]
    ready = max(int(r["end"]) for r in events if r["resource"] == "C2C.StatePageOut")
    assert int(events[-1]["start"]) == ready and events[-1]["resource"] == "C2C.HostOutput"
    u = measure_trace(folder, ready, vxm_slots=16, trace_name="pipeline.csv")
    macs = metrics["macs"]
    for key in ("input_to_output_ready", "compute_window"):
        u[key]["logical_mac"] = macs / (2 * 32 * 32 * u[key]["cycles"])
    u.update(metrics, mxm_units=2, vxm_slots=16, readback=int(events[-1]["end"])-ready)
    (folder / "summary.json").write_text(json.dumps(u, indent=2))
    print(folder, ready, u["nrmse"], flush=True)
    return ready, u["image_bytes"]


def compile_step(args, folder, bn, past):
    decode = past > 0
    cmd = [args.compile, "--input", folder / "kernel.mlir", "--target-config", args.target_config,
           "--weight-bank", "1", "--mxm-execution", "ws", "--kv-cache-capacity", "64"]
    if decode:
        cmd += ["--decode-past-len", str(past), "--decode-current-len", "1"]
    if bn:
        manifest = args.manifests / "qwen3_kv.json"
        cmd += ["--triton-kernels", manifest, "--triton-block-n", str(bn),
                "--triton-attention-projections", "qkvo"]
    plan, image = folder / "plan.mlir", folder / "device.ftlpu"
    run(folder, "plan", [*cmd, "--emit-plan", "--output", plan], "attention_qkvo" if bn else "")
    ir = plan.read_text()
    assert "ftlpu.plan.nmx2_attention" in ir and ir.count("triton_tile =") == (7 if bn else 0)
    assert ("rope_head_group =" in ir) == bool(bn and not decode)
    run(folder, "compile", [*cmd, "--verify-icu-issues", "--output", image], "verified ICU")
    binary = image.read_bytes()
    assert b"NMX2" in binary and b"NVX3" in binary
    replay = folder / "replay.ftlpu"
    run(folder, "replay", [*cmd, "--input-plan", plan, "--output", replay])
    assert binary == replay.read_bytes()
    if decode and bn == 64:
        stale = cmd.copy()
        stale[stale.index("--decode-past-len")+1] = "31"
        run(folder, "stale", [*stale, "--input-plan", plan, "--output", replay], "require replanning", failure=True)
    return image


def execute(args, folder, bn, prefix=None):
    decode = prefix is not None
    image = compile_step(args, folder, bn, 32 if decode else 0)
    env = os.environ.copy()
    env.pop("FTLPU_FILE_RUNNER_KV_PREFIX", None)
    if decode:
        env["FTLPU_FILE_RUNNER_KV_PREFIX"] = str(prefix)
    runner = [args.runner, image, folder / "inputs.txt", folder / "result", folder / "pipeline.csv"]
    if decode and bn == 64:
        empty = env.copy()
        del empty["FTLPU_FILE_RUNNER_KV_PREFIX"]
        missing = subprocess.run(runner, capture_output=True, text=True, env=empty)
        assert missing.returncode and "cached Decode requires" in missing.stderr
    proc = subprocess.run(runner, capture_output=True, text=True, env=env)
    log = proc.stdout + proc.stderr
    (folder / "run.log").write_text(subprocess.list2cmdline(list(map(str, runner))) + "\n" + log)
    assert not proc.returncode and "host_operations=0" in log, log
    if args.exporter:
        epochs = int(re.search(r"execution_epochs=(\d+)", log)[1])
        export_icu(args, folder, epochs)


def export_icu(args, folder, epochs):
    sys.path.insert(0, str(COMPILER.parent / "tools"))
    from model_evidence import icu
    target = json.loads(args.target_config.read_bytes())["target"]["name"]
    for index in range(epochs):
        run(folder, f"icu{index}", [args.exporter, folder / "result.runtime.ftlpu",
                                   folder / "icu" / str(index), "--native-block", str(index)])
        icu(folder / "icu" / str(index) / "index.csv", target=target)


def summarize_chain(root, metrics):
    sys.path.insert(0, str(COMPILER.parent / "tools"))
    from lpu32_trace_utilization import measure_trace
    with (root / "pipeline.csv").open(encoding="utf-8-sig", newline="") as stream:
        events = list(csv.DictReader(stream))
    # Session markers can be run-length encoded. Count every actual transfer.
    def spans(resource):
        result = []
        for r in events:
            if r["resource"] != resource:
                continue
            for j in range(int(r["outer_count"])):
                for i in range(int(r["inner_count"])):
                    offset = i*int(r["inner_interval"]) + j*int(r["outer_interval"])
                    result.append((int(r["start"])+offset, int(r["end"])+offset))
        return sorted(result)
    reads, writes = spans("C2C.StatePageIn"), spans("C2C.StatePageOut")
    outputs = spans("C2C.HostOutput")
    assert len(writes) == len(outputs) == len(metrics) and len(reads) == 2*len(metrics)
    for i, item in enumerate(metrics):
        start, ready = reads[2*i][0], writes[i][1]
        assert outputs[i][0] == ready and (not i or start >= outputs[i-1][1])
        item.update(start=start, ready=ready, readback=outputs[i][1]-ready)
    ready = writes[-1][1]
    u = measure_trace(root, ready, vxm_slots=16, trace_name="pipeline.csv")
    macs = sum(m["macs"] for m in metrics)
    for key in ("input_to_output_ready", "compute_window"):
        u[key]["logical_mac"] = macs/(2*32*32*u[key]["cycles"])
    u.update(macs=macs, mxm_units=2, vxm_slots=16, steps=metrics,
             readback=metrics[-1]["readback"], host_operations=0)
    (root / "summary.json").write_text(json.dumps(u, indent=2))
    print("KV steps", [(m["live"], m["nrmse"]) for m in metrics], "ready", ready)


def chain(args):
    root = args.output_dir.resolve()
    native = getattr(args, "native_only", False)
    pre = root / "prefill"
    pre.mkdir(parents=True, exist_ok=not native)
    arrays = fixture(pre, True, True)
    folders = [pre]
    compile_step(args, pre, 0 if native else 64, 0)
    cmd = [args.runner, "--kv-chain", pre / "device.ftlpu", pre / "inputs.txt", pre / "result",
           root / "pipeline.csv"]
    for i in range(args.decode_steps):
        folder = root / f"decode{i+1}"
        folders.append(folder)
        token = decode_fixture(pre, folder, 715+i)
        arrays[0] = np.concatenate([arrays[0], token])
        compile_step(args, folder, 0 if native else 128, 32+i)
        cmd += [folder / "device.ftlpu", folder / "token.bin", folder / "result"]
    if args.decode_steps > 1:
        run(root, "skip-window", [*cmd[:6], *cmd[9:12]], "consecutive native windows", failure=True)
    run(root, "run", cmd, "host_operations=0")
    log = (root / "run.log").read_text()
    for event in ("state_page_ins", "state_page_outs"):
        assert int(re.search(event + r"=(\d+)", log)[1]) == 2*len(folders)
    reference = cached_reference(arrays)
    metrics = [check_values(folder, arrays, reference, 32+i) for i, folder in enumerate(folders)]
    if native:
        counts = [json.loads((folder/"device.ftlpu.resource_plan.json").read_bytes())["native_blocks"]
                  for folder in folders]
        assert min(counts) > 0 and f"execution_epochs={sum(counts)}" in log.split()
        for folder, count in zip(folders, counts):
            export_icu(args, folder, count)
    summarize_chain(root, metrics)


def test(args):
    timings = {}
    root = args.output_dir.resolve()
    native = getattr(args, "native_only", False)
    for bn in ((0,) if native else (0, 64, 128)):
        base = root if native else root / str(bn)
        pre, dec = [base / name for name in ("cache32", "decode1")]
        pre.mkdir(parents=True, exist_ok=not native)
        arrays = fixture(pre, True, True)
        x = decode_fixture(pre, dec)
        arrays[0] = np.concatenate([arrays[0], x])
        reference = cached_reference(arrays)
        for folder, live in ((pre, 32), (dec, 33)):
            execute(args, folder, bn, pre / "result" if live == 33 else None)
            timings.setdefault(folder.name, {})[bn] = measure(folder, arrays, reference, live)
            if bn:
                assert (folder / "result.0.bin").read_bytes() == (
                    root / "0" / folder.name / "result.0.bin").read_bytes()
    if native:
        return
    winners = {case: min(scores, key=scores.get) for case, scores in timings.items()}
    (root / "tuning.json").write_text(json.dumps(dict(cycles_bytes=timings, best=winners), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("prepare", "compile", "runner", "exporter", "target-config", "manifests", "output-dir"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--decode-steps", type=int, choices=range(1, 33),
                        help="run one prefix and this many Decode steps in one ModelSession")
    parser.add_argument("--native-only", action="store_true",
                        help="run the compiler baseline with KV and Plan replay, without Triton tuning")
    args = parser.parse_args()
    if args.native_only:
        if not __debug__ or args.prepare or not args.exporter:
            parser.error("--native-only requires assertions and an ICU exporter, without preparation or tuning")
        from device_target import sxm_architecture
        for key in list(os.environ):
            if key.startswith("FTLPU_"):
                del os.environ[key]
        os.environ.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_SESSION_BENCHMARK="1",
                          FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture(args.target_config))
    if args.prepare:
        prepare(args.prepare)
    else:
        topology = json.loads(args.target_config.read_bytes())["topology"]
        if topology["tiles_per_slice"] * topology["lanes_per_tile"] != 32:
            sys.exit(77)
        with tempfile.TemporaryDirectory() as tmp:
            args.output_dir = args.output_dir or Path(tmp)
            if args.decode_steps:
                chain(args)
            else:
                test(args)
