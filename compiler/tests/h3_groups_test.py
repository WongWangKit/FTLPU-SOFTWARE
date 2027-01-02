"""Recompile the H3 public-export fixtures and audit two real MAX invocations."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import shutil

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from lpu32_trace_utilization import measure_model_compute
from frontend_stage_replay_test import artifacts, compile_tasks, digest

# Frozen S320 native reference from the independent attention audit.
ATTENTION_SHA = "9be110ae6aa3b4f6c976ae491e07d4deb024f91fc00e4061c21be0411ecc5afb"
NVX3_SHA = "3b2eb8837bc1461c6097e3daa4608138ed2e91098d1fc9296367483dd06d2c0e"
TARGET_SHA = "ab2cd9ebc585dac6af0095de097b3166f60c55eb89e6db6b2f75cc21ad9dcd73"
SUFFIX = ".exe" if os.name == "nt" else ""


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def compile_groups(args):
    args.out.mkdir(parents=True, exist_ok=False)
    cc = args.build / "compiler" / ("ftlpu-compile" + SUFFIX)
    kernel = args.base / "bundle/bound.kernel.mlir"
    source = json.loads((args.base / "compile.json").read_bytes())
    if (source["bound_kernel"] != digest(kernel) or source["target"] != TARGET_SHA or
            digest(args.target_config) != NVX3_SHA):
        raise ValueError("unexpected public Kernel or hardware")
    settings = dict(target_config=args.target_config, icu_compression="raw-macro",
                    sxm_architecture="fifo", mxm_execution="ws")
    device = args.out / "device"
    compiled = compile_tasks(cc, settings, kernel, device)
    if (compiled["physical"] != source["physical"] or compiled["plan"] != source["plan"] or
            len(compiled["tasks"]) != 1):
        raise ValueError("Plan or physical inputs changed")
    schedule = (device / "decoder_layer.schedule.mlir").read_text(encoding="utf-8")
    if ("ftlpu.column_program" in schedule or
            schedule.count("ftlpu.group_program") != compiled["tasks"][0]["vxm_commands"] or
            "ftlpu.group_program" not in schedule):
        raise ValueError("expected all NVX3 frames in verified Schedule")
    compiled.update(compiler=digest(cc), opt=digest(args.build / "compiler" / ("ftlpu_opt" + SUFFIX)), target=digest(args.target_config), scope=args.case,
                    schedule=digest(device / "decoder_layer.schedule.mlir"))
    save(args.out / "compile.json", compiled)
    print("NVX3 schedule", compiled["tasks"], flush=True)


def check_schedule(args):
    """Test a saved Schedule and a rejected mutation of its declared drain."""
    valid = args.out / "device/decoder_layer.schedule.mlir"
    report = json.loads((args.out / "compile.json").read_bytes())
    opt = args.build / "compiler" / ("ftlpu_opt" + SUFFIX)
    if digest(valid) != report["schedule"] or digest(opt) != report["opt"]:
        raise ValueError("unexpected schedule or optimizer")
    invalid = args.out / "truncated-drain.mlir"
    text, count = re.subn(r"frame_interval = [0-9]+(?= : i64, frames = 1 : i64, ftlpu\.group_program)",
                          "frame_interval = 1", valid.read_text(encoding="utf8"), count=1)
    if count != 1:
        raise ValueError("missing NVX3 frame")
    invalid.write_text(text, encoding="utf8")
    for source in (valid, invalid):
        cmd = [opt, "--target-config", args.target_config, "--sxm-architecture", "fifo",
               "--mxm-execution", "ws", "--icu-compression", "raw-macro",
               "--pipeline", "ftlpu-verify-schedule", "--input", source,
               "--output", args.out / ("verified-" + source.name)]
        check = subprocess.run(cmd, capture_output=True, cwd=args.out)
        (args.out / (source.name + ".verify.log")).write_bytes(check.stdout + check.stderr)
        if source == valid:
            check.check_returncode()
        elif check.returncode != 1 or b"inconsistent NVX3 drain" not in check.stderr + check.stdout:
            raise ValueError("expected an explicit NVX3 drain rejection")
    print("verified Schedule and rejected shortened group drain")


def execute(args):
    device = args.out / "device"
    report = json.loads((args.out / "compile.json").read_bytes())
    if any(report[k] != v for k, v in artifacts(device).items()):
        raise ValueError("modified device package")
    runner = args.build / "runtime" / ("resident_stage_pair_runner" + SUFFIX)
    folder = device / "actual"
    folder.mkdir()
    command = list(map(str, (runner, "--package", device / "model.ftlpum", device / "inputs.txt", folder)))
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo", FTLPU_SESSION_PROGRESS="1")
    if args.case == "attention":
        env["FTLPU_WEIGHT_DDR_LAYOUT"] = "AUTO"
    save(folder / "invocation.json", dict(command=command, runner=digest(runner), package=report["package"],
                                         env={k: v for k, v in env.items() if k.startswith("FTLPU_")}))
    with (folder / "execution.log").open("wb") as log:
        subprocess.run(command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)


def actual_dir(args, case, grouped):
    if not grouped and args.baseline_actual:
        return args.baseline_actual
    return case / "device/actual"


def measure(args, case, grouped):
    ffn = args.case == "ffn"
    device = case / "device"
    report = json.loads((case / "compile.json").read_bytes())
    if any(report[k] != v for k, v in artifacts(device).items()):
        raise ValueError("device artifacts differ from compilation")
    actual = actual_dir(args, case, grouped)
    done, = (s for s in (actual / "execution.log").read_text(encoding="utf-8-sig").splitlines()
             if s.startswith("completed task "))
    if not done.startswith("completed task 0 ") or not {"host_operations=0", "device_copies=0"} <= set(done.split()):
        raise ValueError("expected one fully native execution")
    task = actual / "task0"
    image = task / "actual.runtime.ftlpu"
    icu = task / "runtime_icu_programs"
    if not icu.exists():
        export = args.build / "runtime" / ("ftlpu_icu_program_export" + SUFFIX)
        subprocess.run([export, image, icu, "--compute-imem-segments", "--pre-execution-dir",
                        task / "actual.pre_execution"], check=True)
    runs = list(table(icu / "vxm_program.csv"))
    isa = "NVX3" if grouped else "NVX2"
    if (len(runs) != report["tasks"][0]["vxm_commands"] or not runs or
            any(r["isa"] != isa for r in runs)):
        raise ValueError("inconsistent VXM ISA or command count")
    native, = [r for r in table(icu / "native_images.csv") if r["format"].startswith("NVX")]
    if (icu / native["file"]).read_bytes()[:4] != isa.encode() or (grouped and int(native["words"]) > 6144):
        raise ValueError("unexpected VXM store")
    trace = actual / "runtime.pipeline.csv"
    edges = [r for r in table(trace) if r["resource"] in ("Session.Invocation", "C2C.HostInput", "C2C.HostOutput")]
    invocation, = [r for r in edges if r["resource"] == "Session.Invocation"]
    start, end = int(invocation["start"]), int(invocation["end"])
    reads = [r for r in edges if r["resource"] == "C2C.HostOutput"]
    if (not reads or min(int(r["start"]) for r in reads) < end or
            min(int(r["start"]) for r in edges if r["resource"] == "C2C.HostInput") != 0):
        raise ValueError("unexpected input or readback edge")
    readback = sum((int(r["end"])-int(r["start"])) *
                   (int(r["inner_count"])*int(r["outer_count"])-int(r["skip_first"])) for r in reads)
    macs = (dict(up_gate=320*5376*28672, down=320*14336*5376) if ffn else
            dict(qkv_o=4*320*5376*56*128, qk_pv=2*320*320*56*128))
    use = measure_model_compute(actual, end, 2, 320**2, macs, vxm_slots=24 if grouped else 16,
                                sfu_slots=8 if grouped else 0)
    expected = {}
    operations = {}
    for r in table(icu / ("vxm_groups.csv" if grouped else "vxm_columns.csv")):
        if r["operation"] == "Bypass":
            continue
        i = int(r["slot" if grouped else "column"])
        name = f"VXM.SFU{i-16}" if i >= 16 else f"VXM.C{i}"
        expected[name] = expected.get(name, 0) + int(r["repeat"])
        op = r["operation"]
        operations[op] = operations.get(op, 0) + int(r["repeat"])
    if expected != {k: v for k, v in use["active"].items() if v and k.startswith("VXM.")}:
        raise ValueError(f"ICU and observed arithmetic differ: {expected} {use['active']}")
    for key in ("compute_window", "input_to_output_ready"):
        w = use[key]
        w["useful_mac"] = use["logical_macs"] / (w["cycles"] * 4 * 320**2)
    output = actual / "output0.bin"
    reference_path = args.base / "bundle/validation/reference_0.npy"
    ref = np.load(reference_path)
    if ffn:
        def expand(v):
            return (v.astype("<u4") << 16).view("<f4")
        ref = expand(ref.view("<u2"))
        y = expand(np.fromfile(output, "<u2")).reshape(320, 5376)
        audit = json.loads((args.reference.parent / "audit.json").read_bytes())
        ref_hash = audit["reference"]["native_order_w8"]["sha256"]
        if digest(args.reference) != ref_hash:
            raise ValueError("changed independent FFN reference")
        mismatches = int(np.count_nonzero(y.view("<u4") != np.fromfile(args.reference, "<u4").reshape(y.shape)))
    else:
        y = np.fromfile(output, "<f4").reshape(320, 5376)
        ref_hash = ATTENTION_SHA
        mismatches = 0 if digest(output) == ref_hash else None
    if not np.isfinite(y).all() or not np.isfinite(ref).all() or y.shape != ref.shape:
        raise ValueError("nonfinite or unexpected output")
    diff = np.abs(y.astype("f8") - ref)
    framework = dict(bit_differences=int(np.count_nonzero(y.view("<u4") != ref.view("<u4"))),
                     relative_l2=float(np.linalg.norm(diff)/np.linalg.norm(ref.astype("f8"))),
                     max_abs=float(diff.max()), atol=.00002, rtol=.008,
                     outside=int(np.count_nonzero(diff > .00002+.008*np.abs(ref.astype("f8")))))
    framework.update(reference_sha256=digest(reference_path), relative_l2_limit=.001,
                     within_tolerance=bool(framework["outside"] == 0 and framework["relative_l2"] <= .001))
    result = dict(isa=isa, scope=args.case, invocation=[start,end], diagnostic_readback=readback,
                  status="native_match" if mismatches == 0 else "native_mismatch", native_reference=ref_hash,
                  native_mismatches=mismatches, torch_w8=framework, elements=y.size, output=digest(output),
                  arithmetic=operations, compute_utilization=use, linked_image=digest(image), trace=digest(trace), completed=done,
                  vxm_words=int(native["words"]), vxm_runs=len(runs), package=report["package"],
                  target=report["target"], kernel=report["bound_kernel"], plan=report["plan"])
    save(actual / "comparison.json", result)
    return result


def audit(args):
    base = measure(args, args.base, False)
    groups = measure(args, args.out, True)
    if base["arithmetic"] != groups["arithmetic"]:
        raise ValueError("arithmetic operation counts changed")
    if (base["target"] != TARGET_SHA or groups["target"] != NVX3_SHA or
            any(base[k] != groups[k] for k in ("kernel", "plan"))):
        raise ValueError("target or logical graph changed")
    def output(case, grouped):
        return np.fromfile(actual_dir(args, case, grouped) / "output0.bin", "<u2" if args.case == "ffn" else "<u4")
    count = int(np.count_nonzero(output(args.base, False) != output(args.out, True)))
    save(args.out / "comparison.json", dict(before=base, after=groups, bitwise_differences=count))
    if count or any(r["native_mismatches"] != 0 for r in (base, groups)):
        raise ValueError(f"native mismatch, NVX2 vs NVX3 differences {count}")
    if args.archive:
        from run_dense_pipelines import embedded_viewer
        output_dir = args.archive / args.case
        output_dir.mkdir(parents=True, exist_ok=False)
        for name in ("validation/reference_0.npy", "report.json", "input_provenance.json",
                     "bound.kernel.mlir", "bindings.json", "bundle_checksums.json"):
            shutil.copy2(args.base / "bundle" / name, output_dir)
        for root, kind in ((args.base, "NVX2"), (args.out, "NVX3")):
            target = output_dir / kind
            shutil.copytree(actual_dir(args, root, kind == "NVX3"), target)
            shutil.copy2(root / "compile.json", target)
            for name in ("decoder_layer.schedule.mlir", "plan.mlir", "commands.jsonl", "task0.ftlpu",
                         "graph_plan.json", "tasks.json", "lowering_path.json"):
                shutil.copy2(root / "device" / name, target)
            embedded_viewer(Path(__file__).resolve().parents[2] / "tools/pipeline_viewer",
                            target / "runtime.pipeline.csv", target / "pipeline.html",
                            "H3 S320 " + args.case + " " + kind)
            (target / (".lpu-baseline" if kind=="NVX2" else ".lpu-acceptance")).touch()
        shutil.copy2(args.out / "comparison.json", output_dir)
    print(args.case, "bitwise identical", "framework exceptions", groups["torch_w8"]["outside"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "out", "build", "target-config"):
        parser.add_argument("--"+key, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--reference", type=lambda s: Path(s).resolve())
    parser.add_argument("--baseline-actual", type=lambda s: Path(s).resolve())
    parser.add_argument("--archive", type=lambda s: Path(s).resolve())
    parser.add_argument("--case", choices=("ffn", "attention"), required=True)
    parser.add_argument("--stage", choices=("compile", "verify", "execute", "audit", "all"), default="all")
    args = parser.parse_args()
    if args.case == "ffn" and not args.reference:
        parser.error("--reference must identify the independent FFN native_order_w8.f32")
    if args.stage in ("compile", "all"):
        compile_groups(args)
    if args.stage in ("verify", "all"):
        check_schedule(args)
    if args.stage in ("execute", "all"):
        execute(args)
    if args.stage in ("audit", "all"):
        audit(args)
