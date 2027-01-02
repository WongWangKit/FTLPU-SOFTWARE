"""Check automatic column selection for a single W8 projection with a RoPE output."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

from projected_head_plan_test import write_kernel


def require(predicate, problem):
    if not predicate:
        raise AssertionError(problem)


def check_return_routes(schedule, cfg):
    # Each tap observes a passive train. The consumer on the other
    # hemisphere retires it. On its way back to the centre an earlier
    # group must not inject a second word onto that same SR and cycle.
    group = cfg["stream_topology"]["bindings"]["mem"]["slices_per_group"]
    streams = cfg["sr"]["registers_per_lane"] // 2
    transfers = []
    for line in schedule.splitlines():
        if "ftlpu.schedule.mem_transfer " not in line:
            continue
        f = dict(re.findall(r'(\w+) = "?(\w+)', line))
        if any(int(f[k]) != 1 for k in ("group_count", "wave_count", "repeat_interval")):
            continue
        begin = int(f["cycle"])
        transfers.append((int(f["hemisphere"]), int(f["packed_stream"]), int(f["slice"]) // group,
                          begin, begin + int(f["repeat_count"]), f["opcode"]))
    observed = 0
    for side, sr, column, begin, end, op in transfers:
        if op != "write_tap" or sr < streams:
            continue
        peer = (1 - side, sr - streams, column)
        if not any((h, s, x) == peer and w == "write" and a > begin and b - a == end - begin
                   for h, s, x, a, b, w in transfers):
            continue
        observed += 1
        for h, wire, other, first, last, action in transfers:
            if action == "read" and (h, wire) == (side, sr) and other <= column:
                gap = column - other
                require(last <= begin + gap or end + gap <= first,
                        ("passive return collides with local read", side, sr, begin, gap, first))
    return observed


def check(compiler, config, folder, rows, *, disable_overlap=False, heads=11):
    folder.mkdir()
    groups, blocks = write_kernel(folder, m=rows, heads=heads)
    module = folder / "kernel.mlir"
    if disable_overlap:
        kernel = module.read_text(encoding="utf8")
        module.write_text(kernel.replace("module {", "module attributes {ftlpu.projection_consumer_overlap = false} {", 1),
                          encoding="utf8")
    common = [compiler, "--input-stage", "kernel", "--input", module, "--target-config", config,
              "--icu-compression", "raw-macro", "--sxm-architecture", "fifo", "--mxm-execution", "ws",
              "--require-resolved-handoffs"]

    def run(*options, error=None):
        p = subprocess.run([*common, *options], cwd=folder, capture_output=True)
        log = (p.stdout + p.stderr).decode("utf8", "replace")
        require(p.returncode == (0 if error is None else 1) and (error is None or error in log),
                (folder.name, options, log[-750:]))

    run("--emit-plan", "--output", "plan.mlir")
    plan = (folder / "plan.mlir").read_text(encoding="utf8")
    enabled = rows == 320 and not disable_overlap
    for name in ("column_qk", "vxm_qk_products", "vxm_split_results"):
        require(("ftlpu.plan." + name in plan) == enabled, (folder.name, name))
    for name in ("column_flash", "vxm_qkv_overlap"):
        require("ftlpu.plan." + name not in plan, (folder.name, name))
    require("ftlpu.plan.vxm_rne_boundaries" in plan, "lost BF16 boundary")

    def replay(name, error=None):
        run("--input-plan", name, "--emit-device-tasks", "--verify-icu-issues",
            "--output", "tasks.json", error=error)

    def reject(altered, diagnostic):
        require(altered != plan, "ineffective mutation")
        (folder / "invalid.mlir").write_text(altered, encoding="utf8")
        replay("invalid.mlir", diagnostic)

    if not enabled:
        reject(plan.replace("module attributes {", "module attributes {ftlpu.plan.column_qk, ", 1),
               "projected attention Plan requires")
        return

    replay("plan.mlir")
    schedule = (folder / "decoder_layer.schedule.mlir").read_text(encoding="utf8")
    require("ftlpu.schedule.native_vxm_frames " in schedule and "ftlpu.schedule.vxm " not in schedule,
            "expected native vector frames")
    # Multiple independent accumulator rows may interleave. Check final rounding
    # separately for every active unit and accumulator, in device time order.
    tiles = [dict(re.findall(r'(\w+) = "?(\w+)', line)) for line in schedule.splitlines()
             if "ftlpu.schedule.native_w8_tile " in line]
    partial = {}
    finished = 0
    for tile in sorted(tiles, key=lambda x: int(x["cycle"])):
        port = tile["unit_id"], tile["accumulator_row"]
        offset = partial.get(port, 0)
        final = offset + 1 == groups
        expected = "acc_out" if final else ("acc_store" if offset else "store")
        require(tile["backend"] == expected and tile["bf16_output"] == str(final).lower(), (port, offset, tile))
        partial[port] = 0 if final else offset + 1
        finished += int(final)
    require(finished == blocks and not any(partial.values()), ("incomplete K chains", finished, blocks))
    taps = check_return_routes(schedule, json.loads(config.read_bytes()))
    if heads != 11:
        require(taps > 0, "missing passive FIFO capture")
        return
    for name, error in [("vxm_split_results", "incompatible saved MXM result policy"),
                        ("vxm_qk_products", "incompatible saved Q/K product policy")]:
        reject(re.sub(r", ftlpu\.plan\." + name + r"(?=[,} ])", "", plan, count=1), error)
    for name, error in [("column_flash", "NVX2 FlashAttention plan mismatch"),
                        ("vxm_qkv_overlap", "incompatible saved QKV overlap policy")]:
        reject(plan.replace("module attributes {", f"module attributes {{ftlpu.plan.{name}, ", 1), error)
    reject(plan.replace("ftlpu.plan.column_qk,", "ftlpu.plan.column_qk = false,", 1),
           "projected attention Plan requires")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.target_config.read_bytes())
    topo = cfg["topology"]
    if (topo["tiles_per_slice"] * topo["lanes_per_tile"] != 320 or
            cfg["sxm"]["transpose_architecture"] != "fifo" or cfg["vxm"]["alus"] != 16 or
            cfg["mem"]["banks_per_slice"] != 2 or cfg["sr"]["registers_per_lane"] != 64 or
            cfg["throughput"]["mxms_per_hemisphere"] != 2 or
            cfg["throughput"]["mxm_weight_buffers"] != 2):
        raise SystemExit(77)
    with tempfile.TemporaryDirectory() as tmp:
        cc, target, root = args.compile.resolve(), args.target_config.resolve(), Path(tmp).resolve()
        check(cc, target, root / "full", 320)
        check(cc, target, root / "partial", 319)
        check(cc, target, root / "disabled", 320, disable_overlap=True)
        # Cross the last paged W8 band into the ordinary unpack/rotary region.
        check(cc, target, root / "transition", 320, heads=56)
