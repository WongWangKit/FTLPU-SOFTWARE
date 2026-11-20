"""Check the measured Triton selection against the exact CModel-tested binaries."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from make_triton_tuning_table import read_sweep, write_json


def command(options, log):
    result = subprocess.run([str(arg) for arg in options], capture_output=True, text=True)
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"failed command, see {log}")
    return result.stderr


def measured_case(profile):
    candidate = profile["candidates"][0]
    if profile["role"] != "linear":
        return "baseline" if candidate["cycles"] >= profile["baseline_cycles"] else (
            f"triton-n{candidate['block_n']}")
    if candidate["cycles"] >= profile["baseline_cycles"]:
        return "native"
    if "block_m" not in candidate:
        return f"legacy-n{candidate['block_n']}"
    suffix = "-reuse" if candidate["reuse_weights"] else ""
    return (f"m{candidate['block_m']}-n{candidate['block_n']}-k{candidate['block_k']}"
            f"-{candidate['loop_order']}{suffix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("build-dir", "output-dir", "target-config", "table", "manifest"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("sweeps", type=Path, nargs="+")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    table = json.loads(args.table.read_text(encoding="utf-8"))
    reversed_table = deepcopy(table)
    reversed_table["profiles"].reverse()
    for profile in reversed_table["profiles"]:
        profile["candidates"].reverse()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest["kernels"].reverse()
    reverse_table_path, reverse_manifest_path = out / "reversed-table.json", out / "reversed-manifest.json"
    write_json(reverse_table_path, reversed_table)
    write_json(reverse_manifest_path, manifest)
    ext = ".exe" if sys.platform == "win32" else ""
    compiler = args.build_dir.resolve() / f"compiler/ftlpu-compile{ext}"
    graph_compile = args.build_dir.resolve() / f"compiler/ftlpu-graph-compile{ext}"
    verified = []
    different_target = out / "different-target.json"
    different_target.write_bytes(args.target_config.read_bytes() + b"\n")
    checked_target_fallback = False
    for sweep_file in args.sweeps:
        _, profile, _ = read_sweep(sweep_file)
        native_dir = sweep_file.resolve().parent
        case = measured_case(profile)
        linear = profile["role"] == "linear"
        stem = "projection" if linear else "ffn"
        expected = (native_dir / case / f"{stem}.ftlpu").read_bytes()
        folder = out / sweep_file.parent.name
        folder.mkdir(exist_ok=True)
        options = ["--target-config", args.target_config.resolve(), "--mxm-execution", "vector"]
        if linear:
            options += ["--input", native_dir / "projection.stablehlo.mlir", "--verify-icu-issues"]
        else:
            kernel = folder / "ffn.kernel.mlir"
            command([graph_compile, "--input", native_dir / "logical/decoder_layer.graph.json",
                     "--output", kernel, "--emit-kernel"], folder / "graph.log")
            options += ["--input", kernel, "--input-stage", "kernel", "--ffn-schedule", profile["ffn_schedule"]]
        for order, table_path, manifest_path in (
            ("forward", args.table.resolve(), args.manifest.resolve()),
            ("reverse", args.table.resolve(), reverse_manifest_path),
            ("reverse-both", reverse_table_path, reverse_manifest_path),
        ):
            binary = folder / f"{order}.ftlpu"
            log = command([compiler, *options, "--output", binary, "--triton-kernels", manifest_path,
                           "--triton-tuning", table_path], folder / f"{order}.log")
            assert ("Triton measured" in log) == (case not in ("native", "baseline")), log
            assert binary.read_bytes() == expected, f"{folder.name}: {order} did not select {case}"
        # A profile whose candidates do not beat the baseline must emit the native image.
        if linear:
            equal_table = deepcopy(table)
            for entry in equal_table["profiles"]:
                for candidate in entry["candidates"]:
                    candidate["cycles"] = entry["baseline_cycles"]
            no_gain = folder / "no-gain.json"
            write_json(no_gain, equal_table)
            binary = folder / "native.ftlpu"
            log = command([compiler, *options, "--output", binary, "--triton-kernels", args.manifest.resolve(),
                           "--triton-tuning", no_gain], folder / "native.log")
            assert "Triton fallback" in log and "Triton selected" not in log, log
            assert binary.read_bytes() == (native_dir / "native/projection.ftlpu").read_bytes()
            if not checked_target_fallback:
                mismatch_options = options.copy()
                mismatch_options[1] = different_target
                mismatch_binary = folder / "different-target.ftlpu"
                log = command([compiler, *mismatch_options, "--output", mismatch_binary,
                               "--triton-kernels", args.manifest.resolve(), "--triton-tuning",
                               args.table.resolve()], folder / "different-target.log")
                assert "Triton fallback" in log and "Triton selected" not in log, log
                assert mismatch_binary.read_bytes() == binary.read_bytes()
                checked_target_fallback = True
        verified.append(dict(workload=folder.name, selected=case, sha256=sha256(expected).hexdigest()))
        print(f"{folder.name}: {case}, matches measured image in all orders", flush=True)
    write_json(out / "summary.json", verified)


if __name__ == "__main__":
    main()
