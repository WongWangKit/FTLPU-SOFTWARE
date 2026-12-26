"""MAX grouped weight-only FP8 projection across a native image boundary."""
import argparse
import csv
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "compiler/tools")]
from ftlpu_frontend.block_linear import BlockLinear
from lpu32_trace_utilization import measure_trace
from run_fx_device import run_device


def sample():
    # Binary fractions make every partial sum exact, independent of MXM reduction order.
    groups, k, n = 8, 4096, 1024
    codes = torch.randint(-3, 4, (groups*n, k), dtype=torch.int8).to(torch.float8_e4m3fn)
    scales = torch.randint(-3, 4, (groups*n//32, k//32)).float().exp2().to(torch.float8_e8m0fnu)
    layer = BlockLinear(codes, scales, 32, groups=groups)
    x = torch.zeros(8, groups, k, dtype=torch.bfloat16)
    for row, column in enumerate((0, 31, 32, 319, 320, k-1)):
        x[row, :, column] = torch.arange(1, 1+groups)
    x[-2:] = torch.randint(-3, 4, (2, groups, k)).bfloat16()/4
    return layer.eval(), x.flatten(1)


def check_invalid_scale(args):
    # Corrupt only the final scale of the second group. The package must never
    # be emitted, even though the first group is valid.
    codes = torch.ones(1280, 320).to(torch.float8_e4m3fn)
    scales = torch.ones(40, 10).to(torch.float8_e8m0fnu)
    scales.view(torch.uint8)[-1, -1] = 255
    layer = BlockLinear(codes, scales, 32, groups=2)
    out = args.out/"invalid_scale"
    try:
        run_device(layer, (torch.ones(8, 640, dtype=torch.bfloat16),), build=args.build,
                   target=args.target, out=out, device_tasks=True)
    except ValueError as exc:
        if "block scales must be finite and positive in BF16" not in str(exc) or (out/"model.ftlpum").exists():
            raise
    else:
        raise AssertionError("accepted an invalid scale in the final group")


def check_trace(out, launches, macs):
    log = (out/"resident_stage_pair_runner.log").read_text(encoding="utf8")
    completions = [dict(field.split("=", 1) for field in line.split()[3:])
                   for line in log.splitlines() if line.startswith("completed task ")]
    if (len(completions) != launches or int(completions[-1]["device_aliases"]) <= 0 or
            completions[0]["host_uploads"] != completions[-1]["host_uploads"] or
            int(completions[-1]["host_downloads"]) != 1):
        raise AssertionError("missing resident handoff or unexpected host transfer")
    with (out/"runtime.pipeline.csv").open(encoding="utf-8-sig", newline="") as stream:
        events = [r for r in csv.DictReader(stream) if r["resource"] in
                  {"Session.Invocation", "C2C.HostInput", "C2C.HostOutput"}]
    invocations = [r for r in events if r["resource"] == "Session.Invocation"]
    if len(invocations) != launches:
        raise AssertionError("missing device invocation")
    start = min(int(r["start"]) for r in invocations)
    end = max(int(r["end"]) for r in invocations)
    reads = [r for r in events if r["resource"] == "C2C.HostOutput"]
    if not reads or min(int(r["start"]) for r in reads) < end:
        raise AssertionError("expected only final host readback")
    if any(int(r["end"]) > start for r in events if r["resource"] == "C2C.HostInput"):
        raise AssertionError("unexpected host input after first launch")
    timing = measure_trace(out, end, mxms_per_hemisphere=2, vxm_slots=16)
    timing["diagnostic_read_cycles"] = sum(int(r["end"])-int(r["start"]) for r in reads)
    for name in ("input_to_output_ready", "compute_window"):
        window = timing[name]
        window["effective_mac"] = macs/(4*320**2*window["cycles"])
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "target", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(212)
    model, x = sample()
    reference = model(x)
    result, = run_device(model, (x,), build=args.build, target=args.target,
                         out=args.out, device_tasks=True)
    actual = torch.frombuffer(bytearray(result.read_bytes()), dtype=torch.bfloat16).reshape_as(reference)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    tasks = json.loads((args.out/"tasks.json").read_bytes())
    pages = [task["weight_page_uses"] for task in tasks]
    # The 13+3 launch cut splits group 6 after column 639.
    if pages != [13, 3]:
        raise AssertionError(f"test did not exercise the within-group cut: {pages}")
    check_invalid_scale(args)
    errors = (actual.float()-reference.float()).abs().reshape(8, 8, 1024).amax((0, 2))
    summary = dict(weight_page_uses=pages, per_group_max_abs=errors.tolist(),
                   timing=check_trace(args.out, len(tasks), reference.numel()*4096))
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(pages, errors.tolist(), summary["timing"]["input_to_output_ready"])


if __name__ == "__main__":
    main()
