"""Explain an MXM target using completed row launches. No scheduling or simulation."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re

from row_timing import combined, combined_activity, fixed_work_bounds, require, stage_timing


def _minimum_reduction(series, units, budget):
    """Smallest VXM slot count to remove in an optimistic, arithmetic-only model.

    Keep the MXM work in each launch fixed. Reserve its minimum cycles,
    fill the VXM slots in those cycles, then spend additional cycles on
    full groups before partial groups. The last group of a launch cannot
    share slots with a different launch. Ignore all dependencies and ports.
    """
    m, v = units["mxms"], units["vxm_slots"]
    surplus = full = 0
    partial = []
    for x, y in series:
        reserved = (x + m - 1) // m
        budget -= reserved
        extra = max(0, y - reserved * v)
        surplus += extra
        groups, last = divmod(extra, v)
        full += groups
        if last:
            partial.append(last)
    if budget < 0:
        return None  # Impossible even if VXM were free.
    if budget <= full:
        return surplus - budget * v
    return surplus - full * v - sum(sorted(partial, reverse=True)[:budget - full])


def _window_budget(steps, units, floor, full, net, wait, ratio):
    m = units["mxms"]
    work = floor["mxm_slots"]
    require(0 < floor["min_cycles"] <= net <= full - wait, "invalid stage clock")
    allowed = work * ratio.denominator // (m * ratio.numerator)
    pairs = [(s["timing"]["mxm_slots"], s["timing"]["vxm_slots"]) for s in steps]
    reduced = _minimum_reduction(pairs, units, allowed) if work else None
    require((reduced == 0) == (floor["min_cycles"] <= allowed), "inconsistent work bound")
    return dict(
        allowed_cycles=allowed,
        full_cycles_to_recover=max(0, full - allowed),
        net_cycles_to_recover=max(0, net - allowed),
        outside_and_handoffs=full - net - wait,
        pure_wait=wait,
        full_mxm_no_pure_wait=work / (m * (full - wait)),
        arithmetic_min_cycles=floor["min_cycles"],
        arithmetic_max_mxm=floor["max_net_mxm"],
        min_vxm_slots_to_eliminate_net=reduced,
        min_vxm_slots_with_overhead_fixed=(
            _minimum_reduction(pairs, units, allowed - (full - net)) if work else None),
    )


def diagnose(launches, units, percent):
    """Evaluate a requested MXM fraction without converting percentages to binary floats."""
    text = str(percent)
    require(re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{1,9})?", text), "expected a decimal percent")
    ratio = Fraction(text) / 100
    require(0 < ratio <= 1, "target percentage out of range")
    bounds = fixed_work_bounds(launches, units)
    timing = combined([s["timing"] for s in launches], units)
    stages = stage_timing(launches, units)
    full = timing["input_to_output_ready"]["cycles"]
    net = timing["compute_window"]["cycles"]
    overall = _window_budget(launches, units, bounds["aggregate"], full, net,
                         timing["counts"]["pure_wait"], ratio)
    by_role = {}
    for role, stage in stages.items():
        steps = [s for s in launches if s["role"] == role]
        use = stage["compute_window"]["cycles"]
        floor = bounds["stages"][role]
        item = _window_budget(steps, units, floor, stage["input_to_output_ready"]["cycles"],
                          use, stage["pure_wait"], ratio)
        # Unlike the role-local limits above, this is a whole-run bound
        # with all other stages left at their measured durations.
        saved = use - floor["min_cycles"]
        item["whole_net_mxm_if_only_this_stage_ideal"] = (
            timing["counts"]["mxm_slots"] / (units["mxms"] * (net - saved)))
        by_role[role] = item
    return dict(target_mxm_percent=text, units=units, timing=timing, total=overall, stages=by_role,
                assumptions="Fixed MXM slots and serial launch boundaries. Arithmetic only. "
                            "Necessary conditions, not measured speedups. Null means infeasible "
                            "with these MXM slots alone. Utilizations are fractions.")


def from_execution(record, percent):
    launches = record["launches"]
    units = record["timing"]["units"]
    result = diagnose(launches, units, percent)
    require(record["timing"] == result["timing"] and
            record["stage_timing"] == stage_timing(launches, units) and
            record["activity"] == combined_activity(launches) and
            record["fixed_work_bounds"] == fixed_work_bounds(launches, units),
            "execution rollups disagree with the launch records")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("execution", type=Path, help="execution.json from row_device")
    parser.add_argument("--target-mxm-percent", required=True, help="decimal, for example 85")
    args = parser.parse_args()
    print(json.dumps(from_execution(json.loads(args.execution.read_bytes()), args.target_mxm_percent),
                     indent=2, allow_nan=False))
