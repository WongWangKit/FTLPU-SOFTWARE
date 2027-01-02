"""Variable-width tests for planar NVX2 reductions, modulation and row batches.

Run with a MAX FIFO32 NVX2 build. Python supplies the same semantic arguments
to the frontend and reference. Only the C++ compiler positions rows or ports.
"""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess

import torch

from column_affine_test import Affine
from connected_tensor_handoff_test import check_disk_replay
from frontend_stage_replay_test import artifacts, digest
from ftlpu_frontend import export_model
from ftlpu_frontend.pipeline import backend_arguments
from resident_multi_axis_norm_test import native_norm


class NormAffine(torch.nn.Module):
    def forward(self, x, gain, scale, shift):
        if gain.dtype == torch.bfloat16:
            gain = gain.float()
        norm = torch.nn.functional.rms_norm(x.float(), (x.shape[1],), gain, 1.e-5)
        scaled = (norm.bfloat16().float() * scale.float()).bfloat16()
        return (scaled.float() + shift.float()).bfloat16()


def example(normalize, narrow=False, direct=False):
    rows = 320
    width = 1536 if direct else (2688 if narrow else (1472 if normalize else 896))

    def random():
        return torch.randn(rows, width).bfloat16()

    def repeat():
        return torch.randn(rows // 16, width).bfloat16().repeat_interleave(16, dim=0)

    x, shift = random(), repeat()
    if normalize:
        gain, scale = torch.randn(width), repeat()
        if narrow:
            gain = gain.bfloat16()
        normalized = native_norm(x.float().numpy(), gain.float().numpy(), 1.e-5, rows)
        value = torch.from_numpy(normalized).bfloat16().float()
        product = (value * scale.float()).bfloat16().float()
        golden = (product + shift.float()).bfloat16()
        return NormAffine(), (x, gain, scale, shift), [2, 3], golden
    # Use a broadcast addend, as opposed to the gate in a gated residual.
    scale = random()
    product = (x.float() * scale.float()).bfloat16().float()
    return Affine(), (x, scale, shift), [2], (product + shift.float()).bfloat16()


def check_packed_trains(case, graph, schedule):
    """Check actual launch positions and retain the gap at each new frame."""
    packs = {}
    for r in graph["physical_schedule"]["regions"]:
        if "parallel_columns" in r:
            packs.setdefault(r["frame_owner"], []).append(r)
    if not packs:
        if case not in ("norm", "direct"):
            raise ValueError(f"{case} did not pack terminal columns")
        return
    launches = {}
    for line in schedule.splitlines():
        if "ftlpu.schedule.native_vxm_frames" in line:
            fields = dict(re.findall(r"\b(cycle|frame_interval) = (\d+) :", line))
            start = int(fields["cycle"])
            if start in launches:
                raise ValueError("duplicate VXM issue")
            launches[start] = int(fields["frame_interval"])
    groups = sorted(packs.values(), key=lambda group: group[0]["start"])
    previous = None
    for group in groups:
        meta = {(r["start"], r["end"], r["parallel_columns"], r.get("column_issue_advance", 0))
                for r in group}
        if len(meta) != 1:
            raise ValueError("inconsistent packed frame")
        start, end, count, advance = meta.pop()
        if not (count == len(group) and 0 < count <= 4 and end - start == launches.get(start)):
            raise ValueError("terminal region does not match its command")
        if previous is None:
            if advance != 0:
                raise ValueError("standalone prefix advanced")
        elif start - previous < 12 or not 0 < advance <= 12:
            raise ValueError("terminal refill was lost or charged twice")
        previous = end


def test_case(a, normalize, narrow=False, direct=False):
    torch.manual_seed(483)
    name = "direct" if direct else ("narrow" if narrow else ("norm" if normalize else "quarter"))
    root = a.out / name
    root.mkdir(parents=True)
    prog, bundle = root / "device", root / "bundle"
    suffix = ".exe" if os.name == "nt" else ""
    cc = a.build / "compiler" / ("ftlpu-compile" + suffix)
    opt = cc.with_name("ftlpu_opt" + suffix)
    settings = dict(target_config=a.target, icu_compression="raw-macro", sxm_architecture="fifo", mxm_execution="ws")
    module, operands, arguments, golden = example(normalize, narrow, direct)
    export_model(module, bundle, example_inputs=operands, backend_pipeline="ftlpu-kernel-to-plan",
                 backend_tool=opt, backend_options=settings, verify_numerics=True, atol=0, rtol=0)
    kernel = bundle / "bound.kernel.mlir"
    (root / "golden.bin").write_bytes(golden.contiguous().view(torch.uint8).numpy().tobytes())
    prog.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    base = [str(cc), "--input-stage", "kernel", "--input", str(kernel), *backend_arguments(cc, settings),
            "--require-resolved-handoffs"]
    flags = [] if normalize else ["--split-affine-rows"]

    def build(folder, operation, extra, diagnostic=None):
        log = folder / (operation + ".log")
        args = base + extra
        with (root / "commands.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(dict(cwd=str(folder), argv=args)), file=f)
        with log.open("wb") as out:
            rc = subprocess.run(args, cwd=folder, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
        if diagnostic:
            if rc != 1 or diagnostic not in log.read_bytes() or any(folder.glob("*.ftlpu*")) or (folder / "tasks.json").exists():
                raise ValueError(f"missing rejection in {log}")
        elif rc:
            raise ValueError(f"compiler rejected {name} at {log}")

    build(prog, "plan", ["--emit-plan", "--output", "plan.mlir", *flags])
    plan = prog / "plan.mlir"
    attr = "ordered_column_adds" if normalize else "split_affine_rows"
    if "ftlpu.plan." + attr not in plan.read_text(encoding="utf8"):
        raise ValueError(f"{name} did not select {attr}")

    def bind(folder, period, error=None):
        spec = {"broadcast": [dict(argument=i, repeat=period) for i in arguments]}
        cfg = folder / "inputs.json"
        cfg.write_text(json.dumps(spec), encoding="utf8")
        build(folder, "bind", ["--input-plan", str(plan), "--resident-interface", str(cfg),
                               "--emit-device-tasks", "--verify-icu-issues", "--device-task-inputs",
                               "inputs.txt", "--output", "tasks.json"], error)
        return cfg

    descriptor = bind(prog, 16)
    bad = root / "nonuniform"
    bad.mkdir()
    # Forty rows divide both a full word and a quarter. Reject the
    # conflicting values, independently of the local divisibility guard.
    bind(bad, 40, b"non-uniform affine broadcast")
    if not normalize:
        split = root / "cross_group"
        split.mkdir()
        bind(split, 32, b"unsupported affine broadcast")
    replay = root / "replay"
    replay.mkdir()
    (replay / "kernel.mlir").write_bytes(kernel.read_bytes())
    report = check_disk_replay(opt, a.target, plan, replay, env, None, None, resident_interface=descriptor)
    if digest(replay / "paired.graph_plan.json") != digest(prog / "graph_plan.json"):
        raise ValueError("direct and independent bindings differ")
    (task,) = artifacts(prog)["tasks"]
    count = task["vxm_commands"]
    # With five distinct channel words the first four must pair into
    # two independent sums of squares. The partial width remains separate.
    max_frames = 17 if narrow else (11 if normalize else 6)
    if not 0 < count <= max_frames or task["weight_page_uses"]:
        raise ValueError(f"{name} failed to pack the column programs, got {count}")
    graph = json.loads((prog / "graph_plan.json").read_bytes())
    check_packed_trains(name, graph, (prog / "decoder_layer.schedule.mlir").read_text(encoding="utf8"))
    forwarded = [r for r in graph["physical_schedule"]["regions"] if "fifo_reduction_consumer" in r]
    if direct or forwarded:
        # A single-use BF16 capture must be forwarded as a whole group. The
        # last 256 channels still occupy a full FIFO in the direct case.
        readers = [r["fifo_reduction_consumer"] for r in forwarded]
        if not normalize or len(forwarded) != (golden.shape[1] + 319) // 320 or len(set(readers)) != len(forwarded):
            raise ValueError(f"incomplete reduction group {readers}")
    if narrow:
        groups = [r["parallel_columns"] for r in graph["physical_schedule"]["regions"]
                  if "parallel_columns" in r and r["frame_owner"] == r["node"]]
        if not groups or max(groups) != 3 or sum(groups) != (golden.shape[1] + 319) // 320:
            raise ValueError(f"expected at least one three-word affine frame, got {groups}")
    result = dict(width=golden.shape[1], frames=count, forwarded=len(forwarded), native_reference=digest(root / "golden.bin"),
                  image=digest(prog / "task0.ftlpu"), compiler=digest(cc), replay=report, checked=False)
    if a.run:
        runner = a.build / "runtime" / ("resident_stage_pair_runner" + suffix)
        observed = root / "actual"
        with (root / "run.log").open("wb") as out:
            subprocess.run([runner, "--package", prog / "model.ftlpum", prog / "inputs.txt", observed],
                           check=True, env=dict(env, FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo"),
                           stdout=out, stderr=subprocess.STDOUT)
        if digest(observed / "output0.bin") != result["native_reference"]:
            raise ValueError(f"device mismatch in {name}")
        result.update(checked=True, runner=digest(runner))
    (root / "review.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(name, "passed", count, "frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "target", "out"):
        parser.add_argument("--" + key, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--case", choices=("norm", "quarter", "narrow", "direct", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for case in ("norm", "quarter", "narrow", "direct"):
        if args.case in ("all", case):
            test_case(args, case != "quarter", case == "narrow", case == "direct")
