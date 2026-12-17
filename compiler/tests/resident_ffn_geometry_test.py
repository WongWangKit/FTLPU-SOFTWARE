"""Exercise one native FFN lowering at the configured physical row width."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from native_ffn_device_test import check, fixture, kernel


def run_case(args, work, width, weight, intermediate, output):
    work.mkdir(parents=True, exist_ok=True)
    quant = weight == "i8"
    scales = (1 / 32, 1 / 16, 1 / 8) if quant else (1.0,) * 3
    spec = (3, 2 * width if quant else width, 2 * width, width + 5,
            weight, intermediate, output, scales)
    expected = fixture(work, *spec)
    graph = work / "kernel.mlir"
    graph.write_text(kernel(*spec), encoding="utf-8")
    result = None
    for strategy in ("fused", "tail", "auto"):
        command = [args.compile, "--input-stage", "kernel", "--input", graph,
                   "--target-config", args.target_config, "--icu-compression", "raw-macro"]
        if strategy != "auto":
            command += ["--ffn-schedule", strategy]
        plan = work / f"{strategy}.mlir"
        subprocess.run([*command, "--emit-plan", "--output", plan], check=True)
        text = plan.read_text(encoding="utf-8")
        assert "ftlpu.plan.resident_matmuls" in text and text.count("page_rows =") == 3
        if strategy != "auto":
            assert ("overlap_swiglu = true" in text) == (strategy == "fused")
        assert "panel_batch =" in text
        binary = work / f"{strategy}.ftlpu"
        subprocess.run([*command, "--input-plan", plan, "--output", binary,
                        "--verify-icu-issues", "--emit-operator-map"], check=True)
        image = binary.read_bytes()
        assert b"NMX2" in image and b"NVX1" in image
        if strategy == "auto":
            one = work / "one.ftlpu"
            subprocess.run([*command, "--output", one], check=True)
            assert image == one.read_bytes()
            chosen = "fused" if "panel_batch = 1 " in text else "tail"
            assert image == (work / f"{chosen}.ftlpu").read_bytes()
            print(f"width={width}, weight={weight}, auto={chosen}", flush=True)
        prefix = work / strategy
        subprocess.run([args.runner, binary, work / "inputs.txt", prefix,
                        work / f"{strategy}.pipeline.csv"], check=True)
        path = work / f"{strategy}.0.bin"
        check(path, expected, output)
        if result is not None:
            assert result == path.read_bytes(), "changing the handoff schedule changed the output"
        result = path.read_bytes()


def main():
    parser = argparse.ArgumentParser()
    for name in ("compile", "runner", "target-config"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = json.loads(Path(args.target_config).read_text(encoding="utf-8-sig"))
    topology = config["topology"]
    width = topology["tiles_per_slice"] * topology["lanes_per_tile"]
    # The largest FP32 fixture needs 20 west data planes and 15 weight
    # planes with dedicated roles. Each page contains four physical tiles.
    memory = config.get("memory", {})
    slices = config["mem"]["slices_per_hemisphere"]
    split = memory.get("w8a16_weight_slice_base", 0)
    if config["mem"]["rows_per_bank"] < 4 * width or (
            memory.get("dedicated_slice_roles", False) and (split < 20 or slices - split < 15)):
        print("The two-panel, full-K resident test does not fit this target")
        raise SystemExit(77)
    with tempfile.TemporaryDirectory() as tmp:
        work = args.output_dir or Path(tmp)
        run_case(args, work / "w8", width, "i8", "bf16", "bf16")
        run_case(args, work / "bf16", width, "bf16", "f32", "f32")


if __name__ == "__main__":
    main()
