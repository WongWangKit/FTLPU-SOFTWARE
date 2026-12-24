"""Replay a standalone GDN recurrence with carried FP32 state on the raw-macro CModel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from lpu32_trace_utilization import measure_trace
from deepseek_v41_qkv_norm_test import trace_times


def run(command, **kwargs):
    subprocess.run(command, check=True, **kwargs)


def bf16(value):
    bits = np.ascontiguousarray(value, dtype="<f4").view("<u4")
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")


def fixtures(out, t, heads, k, v, fp16, narrow_reload):
    rng = np.random.default_rng(124)
    def narrow(data):
        return data.astype("<f2") if fp16 else bf16(data)
    def widen(bits):
        return bits.astype("<f4") if fp16 else (bits.astype("<u4") << 16).view("<f4")
    q, key, value = [narrow(rng.normal(0, .12, (t, heads, dim))) for dim in (k, k, v)]
    decay = rng.uniform(.6, .99, (t, heads)).astype("<f4")
    beta = rng.uniform(.1, .8, decay.shape).astype("<f4")
    state = rng.normal(0, .07, (heads, k, v)).astype("<f4")
    inputs = []
    for i, data in enumerate((q, key, value, decay, beta, state)):
        path = out / f"input{i}.bin"
        data.tofile(path)
        inputs.append(str(path))
    manifest = out / "inputs.txt"
    manifest.write_text("\n".join(inputs) + "\n")
    q, key, value = map(widen, (q, key, value))
    outputs = []
    def reload_word(x):
        return (x.view("<u4") & 0xffff0000).view("<f4") if narrow_reload else x
    for i in range(t):
        scaled = reload_word(state) * reload_word(decay[i, :, None, None])
        previous = np.add.reduce(reload_word(scaled) * key[i, :, :, None], axis=1)
        residual = value[i] - reload_word(previous)
        delta = reload_word(beta[i, :, None]) * reload_word(residual)
        correction = key[i, :, :, None] * reload_word(delta)[:, None, :]
        state = reload_word(scaled) + reload_word(correction)
        outputs.append(np.add.reduce(reload_word(state) * q[i, :, :, None], axis=1))
    return manifest, widen(narrow(np.stack(outputs))), state, widen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("opt", "compiler", "runner", "input", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--decode-bf16-reload", action="store_true")
    parser.add_argument("--partition", action="store_true")
    parser.add_argument("--wide-value", action="store_true")
    parser.add_argument("--export-icu", type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t, h, k, v = args.tokens, 2, 32, 64 if args.wide_value else 32
    source = args.input.read_text()
    if t != 32 or v != 32:
        qkv = [f"tensor<{t}x{h * dim}xbf16>" for dim in (k, k, v)]
        gate = f"tensor<{t}x{h}xf32>"
        matrix = f"tensor<{h*k}x{v}xf32>"
        types = [*qkv, gate, gate, matrix]
        names = ["%q", "%k", "%v", "%decay", "%beta", "%state"]
        params = ", ".join(f"{n}: {typ}" for n, typ in zip(names, types))
        outputs = f"{qkv[2]}, {matrix}"
        source = (f"module {{ func.func @scan({params}) -> ({outputs}) {{\n"
                  f"%y, %s = ftlpu.kernel.gated_delta_rule {', '.join(names)} "
                  f"{{heads={h}:i64, key_dim={k}:i64, value_dim={v}:i64}} "
                  f": ({', '.join(types)}) -> ({outputs})\n"
                  f"return %y, %s : {outputs} \n}} }}")
    policies = []
    if args.partition:
        policies.append("ftlpu.gdn_partition_heads=true")
    if args.decode_bf16_reload:
        if t != 1 or args.fp16:
            parser.error("decode BF16 reload requires a single BF16 token")
        policies.append("ftlpu.vector_bf16_spill=true")
    if policies:
        source = source.replace("module {", "module attributes {" + ",".join(policies) + "} {", 1)
    if args.fp16:
        source = source.replace("bf16", "f16")
    kernel, plan, tensor = [out / (name + ".mlir") for name in ("kernel", "plan", "tensor")]
    kernel.write_text(source)
    program = out / "program.ftlpu"
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        def stage(name, src, dst, *extra):
            run([args.opt, "--pipeline", name, "--input", src, "--output", dst, *extra])
        stage("ftlpu-kernel-to-plan", kernel, plan, "--require-resolved-handoffs")
        stage("ftlpu-verify-plan", plan, work / "verified.mlir", "--kernel-input", kernel)
        stage("ftlpu-plan-to-tensor", plan, tensor, "--kernel-input", kernel, "--require-resolved-handoffs")
        stage("ftlpu-kernel-to-tensor", kernel, work / "one.tensor.mlir")
        assert tensor.read_text().strip() == (work / "one.tensor.mlir").read_text().strip()
        ir = plan.read_text()
        policy = "decode_bf16_reload" if args.decode_bf16_reload else "fixed_port_scan"
        alternate = "fixed_port_scan" if args.decode_bf16_reload else "decode_bf16_reload"
        assert f'strategy = "{policy}"' in ir and "base_row" not in ir
        damaged = work / "damaged.mlir"
        damaged.write_text(ir.replace(f'strategy = "{policy}"', f'strategy = "{alternate}"', 1))
        rejected = subprocess.run([args.opt, "--pipeline", "ftlpu-plan-to-tensor", "--input", damaged,
                                   "--kernel-input", kernel, "--output", work / "rejected.mlir"], capture_output=True)
        assert rejected.returncode and b"GDN strategy or port geometry" in rejected.stderr
        schedule = work / "schedule.mlir"
        stage("ftlpu-tensor-to-schedule", tensor, schedule)
        for entry, src, dst in (("schedule", schedule, program), ("kernel", kernel, work / "one.ftlpu")):
            run([args.compiler, "--input-stage", entry, "--input", src, "--output", dst, "--icu-compression", "raw-macro"])
        assert program.read_bytes() == (work / "one.ftlpu").read_bytes()
    manifest, expected, state, widen = fixtures(out, t, h, k, v, args.fp16, args.decode_bf16_reload)
    trace = out / "runtime.pipeline.csv"
    env = dict(os.environ, FTLPU_FILE_RUNNER_MODEL_SESSION="1")
    if args.fp16:
        dtype = "<f2"
    else:
        dtype = "<u2"
    with (out / "runtime.log").open("w") as log:
        run([args.runner, program, manifest, out / "actual", trace], env=env, stdout=log, stderr=subprocess.STDOUT)
    actual = widen(np.fromfile(out / "actual.0.bin", dtype)).reshape(expected.shape)
    carried = np.fromfile(out / "actual.1.bin", "<f4").reshape(state.shape)
    err = [float(np.max(np.abs(x-y))) for x, y in ((actual, expected), (carried, state))]
    print("max absolute error (output, state)", err, flush=True)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
    np.testing.assert_allclose(carried, state, rtol=0, atol=1e-6)
    if args.export_icu:
        run([args.export_icu, out / "actual.runtime.ftlpu", out / "icu_program", "--pre-execution-dir",
             out / "actual.pre_execution", "--compute-imem-segments"])
    times = trace_times(trace)
    target = json.loads(args.target_config.read_bytes())
    side = target["throughput"]["mxms_per_hemisphere"]
    slots = target["vxm"]["alus"]
    usage = measure_trace(out, times["cold_cycles_through_compute"], cold_duration=True,
                          mxms_per_hemisphere=side, vxm_slots=slots)
    result = dict(tokens=t, heads=h, key_dim=k, value_dim=v, input_dtype="fp16" if args.fp16 else "bf16",
                  state_dtype="fp32", strategy=policy, mxm_count=side*2, vxm_slots=slots, max_abs_error=err, raw_sha256=hashlib.sha256(program.read_bytes()).hexdigest(),
                  timing=times, gross=usage["input_to_output_ready"], net=usage["compute_window"])
    (out / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
