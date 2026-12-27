"""Run two connected W8A16 projections through detailed DMA on the LPU32 target.

Use --build for the configured SOFTWARE build and --out for the parent of a
fresh run directory. The same interpreter runs torch.export unless a Windows
host requests --wsl-distro, in which case only the capture step runs in WSL.
The host needs NumPy and Python 3.11+ for the independent Stream replay test.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

SW = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SW / "compiler/tools"), str(SW / "tools")]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def write_json(file, data):
    file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def capture(folder, opt):
    import torch
    from ftlpu_frontend import export_model
    from ftlpu_frontend.block_linear import BlockLinear
    from ftlpu_frontend.kernel import tool_path

    torch.set_num_threads(1)
    torch.manual_seed(821)
    x = torch.randint(-16, 17, (32, 64)).float().div(64).bfloat16()

    def projection(n, k, scale):
        codes = torch.randint(-8, 9, (n, k), dtype=torch.int8)
        scales = torch.full((n // 32, k // 32), scale, dtype=torch.float32)
        return BlockLinear(codes, scales, 32)

    model = torch.nn.Sequential(projection(256, 64, 1 / 64), projection(128, 256, 1 / 32)).eval()
    with torch.inference_mode():
        eager = model(x)
    require(eager.shape == (32, 128) and eager.dtype == torch.bfloat16 and torch.isfinite(eager).all(),
            "invalid PyTorch reference")
    (folder / "expected.bin").write_bytes(eager.contiguous().view(torch.uint8).numpy().tobytes())
    bundle = folder / "export"
    export_model(model, bundle, example_inputs=(x,), backend_tool=opt, verify_numerics=True,
                 rtol=0, atol=0, materialize_inputs=True)
    source = (bundle / "model.kernel.mlir").read_text(encoding="utf-8")
    require(source.count("ftlpu.kernel.matmul") == source.count("rhs_block_scales") == 2,
            "expected two block-scaled Kernel matmuls")
    # Convert only the input list across the Linux/Windows boundary.
    files = (bundle / "inputs.txt").read_text(encoding="utf-8").splitlines()
    require(files and all(Path(p).is_file() for p in files), "unmaterialized input")
    (bundle / "logical_inputs.txt").write_text(
        "".join(tool_path(Path(p), opt) + "\n" for p in files), encoding="utf-8")
    write_json(folder / "capture.json", dict(torch=torch.__version__, seed=821, source="nn.Sequential",
        layers=["BlockLinear(64,256)", "BlockLinear(256,128)"], weights="INT8", block=32,
        scales=[1 / 64, 1 / 32], activation="BF16", input=[32, 64], output=[32, 128],
        state=[], capture="torch.export.export", kernel="ftlpu-verify-kernel", rtol=0, atol=0))


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def verify(folder, config):
    import numpy as np
    import model_evidence
    from analyze_runtime_pipeline import windows
    from lpu32_trace_utilization import measure_model_compute

    base = folder / "base"
    expected = np.fromfile(folder / "expected.bin", dtype="<u2").reshape(32, 128)
    actual = np.fromfile(base / "actual.0.bin", dtype="<u2").reshape(expected.shape)

    def f32(t):
        return (t.astype("<u4") << 16).view("<f4")

    comparison = dict(shape=list(actual.shape), values=actual.size,
                      mismatches=int((expected != actual).sum()),
                      max_abs=float(np.max(np.abs(f32(actual) - f32(expected)))))
    write_json(base / "comparison.json", comparison)
    require(comparison["mismatches"] == 0, comparison)
    trace = base / "runtime.pipeline.csv"
    index = base / "runtime_icu_programs/index.csv"
    model_evidence.trace(trace)
    model_evidence.icu(index, target=config["target"]["name"])
    active = [r["resource"] for r in records(index) if r["active"] in ("true", "1")]
    require("c2c_dma" in active and "mem" in active, "missing executed DMA or MEM programs")
    rows = records(trace)

    def events(name):
        return [interval for row in rows if row["resource"] == name for interval in windows(row)]

    require(events("ICU.ProgramLoad") and events("ICU.ProgramStart"), "missing physical ICU startup")
    ready = max(end for start, end in events("Session.Invocation"))
    host = events("C2C.HostOutput")
    require(host and min(start for start, end in host) >= ready, "invalid host readback")
    word = (config["topology"]["tiles_per_slice"] * config["topology"]["lanes_per_tile"]
            * config["mem"]["bytes_per_lane"])
    hw = config["throughput"]
    usage = measure_model_compute(base, ready, hw["mxms_per_hemisphere"],
        hw.get("mxm_rows", word) * hw.get("mxm_columns", word),
        {"projection": 32 * 64 * 256, "down": 32 * 256 * 128}, vxm_slots=config["vxm"]["alus"])
    for name in ("compute_window", "input_to_output_ready"):
        w = usage[name]
        w["mxm_useful_mac_utilization"] = usage["logical_macs"] / (
            w["cycles"] * usage["mxm_count"] * usage["macs_per_mxm_cycle"])
    write_json(base / "trace_usage.json", usage)
    log = (folder / "execution.log").read_text(encoding="utf-8", errors="replace")
    require("sxm_architecture=" + config["sxm"]["transpose_architecture"] in log.split(),
            "unexpected runtime architecture")
    stats = {k: int(v) for k, v in re.findall(r"\b([a-z_]+)=(\d+)\b", log)}
    graph = json.loads((base / "graph_plan.json").read_bytes())
    pages = len(graph["weight_page_placements"])
    require(stats["weight_page_prefetches"] == pages and 1 <= stats["execution_epochs"] <= 1 + pages,
            "weight uploads or device epochs do not match the connected graph")
    require(stats["host_operations"] == 0 and stats["instruction_load_cycles"] > 0
            and stats["weight_page_prefetch_bytes"] > 0, "expected native ModelSession with page DMA")
    return dict(comparison=comparison, stats=stats, output_ready_cycle=ready,
                diagnostic_readback_cycles=sum(end - start for start, end in host),
                active_icu_programs=len(active), trace_events=len(rows), usage=usage)


def capture_command(args, folder, opt):
    script = Path(__file__).resolve()
    if not args.wsl_distro:
        return [sys.executable, "-X", "utf8", "-B", script, "--capture-opt", opt, "--out", folder]

    # Let WSL resolve each drive and its mount prefix, including non-default mounts.
    wsl = ["wsl.exe", "-d", args.wsl_distro, "--exec"]

    def linux(path):
        return subprocess.check_output([*wsl, "wslpath", "-u", str(path)], encoding="utf-8").strip()

    return [*wsl, args.wsl_python or "python3", "-B", linux(script),
            "--capture-opt", linux(opt), "--out", linux(folder)]


def run(args):
    build = args.build.resolve(strict=True)
    params = {}
    for line in (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("FTLPU_") and "=" in line:
            key, value = line.split("=", 1)
            params[key.split(":")[0]] = value
    require(params["FTLPU_DDR_TIMING"] == "BANKED" and params["FTLPU_DETAILED_DMA"] == "ON",
            "configure with FTLPU_DDR_TIMING=BANKED and FTLPU_DETAILED_DMA=ON")
    target = (build / params["FTLPU_HARDWARE_CONFIG"]).resolve(strict=True)
    config = json.loads(target.read_bytes())
    require(config["target"]["name"] == "ftlpu-lpu32", "this test uses the LPU32 target")

    def tool(path):
        filename = path + (".exe" if os.name == "nt" else "")
        return (build / filename).resolve(strict=True)

    opt = tool("compiler/ftlpu_opt")
    compiler = tool("compiler/ftlpu-compile")
    runner = tool("runtime/compiled_stage_file_runner")
    export_icu = tool("runtime/ftlpu_icu_program_export")
    args.out.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=args.out.resolve(), prefix="projection-"))
    print(folder, flush=True)
    base, bundle = folder / "base", folder / "export"
    base.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env.update(TMP=str(folder), TEMP=str(folder), TMPDIR=str(folder))

    def invoke(name, args, **flags):
        print(name, flush=True)
        log = folder / (name + ".log")
        with log.open("wb") as f:
            f.write((subprocess.list2cmdline(list(map(str, args))) + "\n").encode())
            f.flush()
            proc = subprocess.run(args, cwd=base, env=dict(env, **flags), stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print(log.read_text(encoding="utf-8", errors="replace")[-2600:], flush=True)
            proc.check_returncode()

    invoke("capture", capture_command(args, folder, opt))
    shutil.copyfile(bundle / "model.kernel.mlir", base / "kernel.mlir")
    invoke("compile", [compiler, "--input-stage", "kernel", "--input", "kernel.mlir",
        "--target-config", target, "--mxm-execution", "ws", "--icu-compression", "raw-macro",
        "--logical-inputs", bundle / "logical_inputs.txt", "--require-resolved-handoffs",
        "--emit-device-tasks", "--verify-icu-issues", "--device-task-inputs", "inputs.txt",
        "--output", "tasks.json"])
    task, = json.loads((base / "tasks.json").read_bytes())
    replay = {}
    for mode, flags in (("saved", []), ("fresh", ["--fresh-plan"])):
        invoke(mode, [sys.executable, "-X", "utf8", "-B", SW / "compiler/tests/connected_tensor_handoff_test.py",
                      "--compile", compiler, "--opt", opt, "--target-config", target, "--case", base,
                      "--export", bundle, "--out", folder / mode, *flags])
        result = json.loads((folder / mode / "check.json").read_bytes())
        require(result["replayed_ops"] > 0 and result["rejected"] and all(result["same"].values()),
                f"incomplete Stream replay {mode}")
        replay[mode] = {k: result[k] for k in ("same", "replayed_ops", "rejected")}
    invoke("execution", [runner, task["image"], "inputs.txt", "actual", "runtime.pipeline.csv"],
           FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_SESSION_BENCHMARK="1",
           FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=config["sxm"]["transpose_architecture"])
    invoke("export_icu", [export_icu, "actual.runtime.ftlpu", "runtime_icu_programs", "--pre-execution-dir",
                          "actual.pre_execution", "--compute-imem-segments"])
    summary = dict(status="passed", build=str(build),
                   capture=json.loads((folder / "capture.json").read_bytes()), target=str(target),
                   timing="BANKED", detailed_dma=True, replay=replay, **verify(folder, config))
    write_json(folder / "summary.json", summary)
    print(folder / "summary.json", summary["comparison"])
    for key in ("input_to_output_ready", "compute_window"):
        print(key, summary["usage"][key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="parent of fresh run directories")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", type=Path, help="SOFTWARE CMake build with compiler and runtime tools")
    mode.add_argument("--capture-opt", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--wsl-distro", help="use this WSL distribution for PyTorch capture")
    parser.add_argument("--wsl-python", help="Python inside WSL (default python3)")
    args = parser.parse_args()
    if args.wsl_python and not args.wsl_distro:
        parser.error("--wsl-python requires --wsl-distro")
    if args.wsl_distro and os.name != "nt":
        parser.error("--wsl-distro requires a Windows host")
    if args.capture_opt:
        # Keep temporary Kernel verification files accessible to the host tools.
        folder = args.out.resolve(strict=True)
        os.environ.update(TMP=str(folder), TEMP=str(folder), TMPDIR=str(folder),
                          OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        capture(folder, args.capture_opt.resolve(strict=True))
    else:
        run(args)


if __name__ == "__main__":
    main()
