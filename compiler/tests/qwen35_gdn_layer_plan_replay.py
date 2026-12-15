"""Replay a saved whole-layer W8A16 Qwen3.5 GDN graph and check all three raw outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from deepseek_v41_qkv_norm_test import trace_times
from lpu32_trace_utilization import measure_trace


def check_outputs(folder, package):
    metadata = json.loads((package / "metadata.json").read_text())
    checks = {}
    for index, (name, reference) in enumerate([
        ("hidden", "golden.output.bf16.bin"),
        ("state", "golden.recurrent_state.f32.bin"),
        ("conv_state", "golden.conv_state.bf16.bin"),
    ]):
        def read(path):
            if index == 1:
                return np.fromfile(path, "<f4").astype(np.float64)
            bits = np.fromfile(path, "<u2").astype(np.uint32) << 16
            return bits.view(np.float32).astype(np.float64)

        actual = read(folder / f"actual.{index}.bin")
        expected = read(package / reference)
        if name == "conv_state":
            # The public Kernel ABI is [tap, channel], the checkpoint is [channel, tap].
            expected = expected.reshape(metadata["conv_state_shape"]).T.flatten()
        if expected.shape != actual.shape or not expected.size:
            raise ValueError(f"{name} output shape {actual.shape}, expected {expected.shape}")
        norm = np.linalg.norm(expected)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(f"{reference} needs a finite nonzero reference for relative error")
        nonfinite = int(np.count_nonzero(~np.isfinite(actual)))
        error = cosine = maximum = None
        if not nonfinite:
            error = float(np.linalg.norm(actual - expected) / norm)
            actual_norm = np.linalg.norm(actual)
            if actual_norm:
                cosine = float(np.dot(actual, expected) / (norm * actual_norm))
            maximum = float(np.max(np.abs(actual - expected)))
        checks[name] = dict(elements=actual.size, nonfinite=nonfinite, max_abs=maximum,
                            nrmse=error, cosine=cosine)
        checks[name]["pass"] = cosine is not None and cosine >= .999 and error <= .03
    return checks


def acceptance(folder, package):
    outputs = check_outputs(folder, package)
    timing = trace_times(folder / "runtime.pipeline.csv")
    usage = measure_trace(folder, timing["cold_cycles_through_compute"], cold_duration=True)
    invocations = re.findall(r'"ftlpu\.kernel\.matmul".*?<\{(.*?)\}>', (folder / "kernel.mlir").read_text())
    projection_macs = 0
    for attrs in invocations:
        sizes = dict(re.findall(r"\b([mkn]) = (\d+) : i64", attrs))
        projection_macs += int(sizes["m"]) * int(sizes["n"]) * int(sizes["k"])
    gross, net = usage["input_to_output_ready"], usage["compute_window"]
    for window in (gross, net):
        window["projection_logical_mac_utilization"] = projection_macs / (2 * 32 * 32 * window["cycles"])
    report = dict(numerical_pass=all(row["pass"] for row in outputs.values()), outputs=outputs,
                  limits=dict(nrmse=.03, cosine=.999), timing=timing, gross=gross, net=net,
                  mxm_units=2, vxm_slots=8, projection_macs=projection_macs,
                  projection_count=len(invocations), hardware_log=(folder / "runner.log").read_text().splitlines()[-1],
                  runtime_sha256=hashlib.sha256((folder / "actual.runtime.ftlpu").read_bytes()).hexdigest())
    (folder / "acceptance.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("kernel", "package", "target", "opt", "compiler", "runner", "exporter", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--logical-inputs-dir", type=Path,
                        help="directory containing the logical input files named by the Kernel")
    args = parser.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    graph = args.kernel.read_text(encoding="utf-8-sig")
    graph, count = re.subn(r'ftlpu\.artifact_directory\s*=\s*"(?:[^"\\]|\\.)*"',
                           lambda _: "ftlpu.artifact_directory = " + json.dumps(str(folder)), graph)
    if count != 1:
        raise ValueError("expected one whole-layer Kernel artifact directory")
    if args.logical_inputs_dir:
        def relocate(match):
            files = [str((args.logical_inputs_dir / PureWindowsPath(name).name).resolve())
                     for name in json.loads(match[1])]
            return "ftlpu.logical_inputs = " + json.dumps(files)
        graph, count = re.subn(r"ftlpu\.logical_inputs = (\[[^\]]*\])", relocate, graph)
        if count != 1:
            raise ValueError("expected one list of logical inputs")
    kernel = folder / "kernel.mlir"
    kernel.write_text(graph, encoding="utf-8")
    flags = ["--target-config", args.target.resolve(), "--icu-compression", "raw-macro",
             "--require-resolved-handoffs"]
    opt = args.opt.resolve()
    plan = folder / "saved.plan.mlir"
    split = folder / "split.mlir"
    one = folder / "one.mlir"

    def run(*argv, **kwargs):
        subprocess.run(argv, check=True, cwd=folder, **kwargs)

    run(opt, "--pipeline", "ftlpu-kernel-to-plan", "--input", kernel, "--output", plan, *flags)
    run(opt, "--pipeline", "ftlpu-plan-to-tensor", "--kernel-input", kernel,
        "--input", plan, "--output", split, *flags)
    run(opt, "--pipeline", "ftlpu-kernel-to-tensor", "--input", kernel, "--output", one, *flags)
    if split.read_bytes().rstrip() != one.read_bytes().rstrip():
        raise AssertionError("independent Plan replay changed physical Tensor bindings")
    program = folder / "after.ftlpu"
    run(args.compiler.resolve(), "--input-stage", "kernel", "--input", kernel, "--input-plan", plan,
        "--output", program, *flags)
    env = dict(os.environ, FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="wide")
    with (folder / "runner.log").open("w") as log:
        run(args.runner.resolve(), program, folder / "inputs.txt", folder / "actual",
            folder / "runtime.pipeline.csv", env=env, stdout=log, stderr=subprocess.STDOUT)
    run(args.exporter.resolve(), folder / "actual.runtime.ftlpu", folder / "icu",
        "--pre-execution-dir", folder / "actual.pre_execution", "--compute-imem-segments")
    report = acceptance(folder, args.package.resolve())
    print(json.dumps(report, indent=2))
    return 0 if report["numerical_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
