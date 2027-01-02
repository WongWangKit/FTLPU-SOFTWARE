"""Audit row launches using logical extents from C++ and actual device clocks.

Each runner invocation owns a local clock. Concatenate these clocks in issue
order. A read needed by the next package is inside the end-to-end window.
Only the final download after the last public result is diagnostic there.
Also report the sum excluding all terminal stripe diagnostics for comparison
with experiments that measured individual stripes in separate processes.
"""
from collections import Counter
import csv
import re
from math import prod

from lpu32_trace_utilization import measure_trace, vxm_bypass


def require(ok, message):
    if not ok:
        raise ValueError(message)


def capacity(config):
    topology = config["topology"]
    word = topology["lanes_per_tile"] * topology["tiles_per_slice"]
    per_side = config["throughput"]["mxms_per_hemisphere"]
    columns = config["vxm"]["alus"]
    require(topology["hemispheres"] == 2 and min(word, per_side, columns) > 0, "row target")
    return {"mxms": 2 * per_side, "macs_per_mxm_cycle": word * word, "vxm_slots": columns}


def raw_timing(root, calls, units, *, activity=None):
    """Check one measured session including any intermediate host downloads."""
    require(calls and len({t["call"] for t in calls}) == len(calls), "missing or duplicate row call")
    logical = 0
    for task in calls:
        factors = task["logical_mac_factors"]
        require(len(factors) == 4 and all(type(n) is int and n > 0 for n in factors)
                and type(task["terminal_output"]) is bool, "invalid row work receipt")
        logical += prod(factors)
    calls_issued, reads = [], []
    last_active = 0
    with (root / "runtime.pipeline.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            resource = r["resource"]
            if resource not in ("Session.Invocation", "C2C.HostOutput"):
                if re.fullmatch(r"MXM\.[EW]\d+\.Compute|VXM\.C\d+", resource) and not (
                        resource.startswith("VXM.") and vxm_bypass(r["detail"])):
                    # measure_trace intentionally clips a trace to a requested
                    # interval. A complete launch must also prove no arithmetic
                    # was clipped, including the last iteration of a Macro.
                    lo, hi = int(r["start"]), int(r["end"])
                    n, m = int(r["inner_count"]), int(r["outer_count"])
                    di, do = int(r["inner_interval"]), int(r["outer_interval"])
                    skip = int(r["skip_first"])
                    require(0 <= lo < hi and n > 0 and m > 0 and di >= 0 and do >= 0
                            and skip in (0, 1), "invalid issued operation")
                    if n * m > skip:
                        last_active = max(last_active, hi + (n - 1) * di + (m - 1) * do)
                continue
            require(int(r["inner_count"]) == int(r["outer_count"]) == 1
                    and not int(r["skip_first"]), "expected a single session interval")
            lo, hi = int(r["start"]), int(r["end"])
            require(0 <= lo < hi, "invalid session interval")
            if resource == "Session.Invocation":
                calls_issued.append((lo, hi))
            else:
                reads.append((lo, hi))
    calls_issued.sort()
    reads.sort()
    require(len(calls_issued) >= len(calls) and len(reads) >= len(calls),
            "missing device invocation or output")
    first, last = calls_issued[0][0], calls_issued[-1][1]
    events = sorted(calls_issued + reads)
    require(reads[0][0] >= first and reads[-1][0] >= last and
            all(b <= c for (_, b), (c, _) in zip(events, events[1:])), "overlapping invocation or output")
    require(0 < last_active <= last, "missing arithmetic or operation outside call")
    stats = measure_trace(root, last, mxms_per_hemisphere=units["mxms"] // 2,
                          vxm_slots=units["vxm_slots"], collect_activity=activity is not None)
    wall, net = stats["input_to_output_ready"], stats["compute_window"]
    require(wall["start_cycle"] <= first and wall["end_cycle_exclusive"] == last
            and net["cycles"] > 0, "missing invocation or incorrect time origin")
    for name in ("mxm", "vxm"):
        slot_count = sum(v for k, v in stats["active"].items() if k.startswith(name.upper()+"."))
        require(slot_count == net[name+"_slot_cycles"], "arithmetic outside call")
    require(logical <= units["macs_per_mxm_cycle"] * net["mxm_slot_cycles"],
            "useful MACs exceed issued capacity")
    # Early output downloads already belong to the ready window. Count their
    # time once. A row launch never mixes terminal and intermediate outputs.
    terminal = calls[-1]["terminal_output"]
    require(all(t["terminal_output"] == terminal for t in calls), "inconsistent row outputs")
    early = sum(b - a for a, b in reads if b <= last)
    external = wall["cycles"] - net["invocation_cycles"]
    require(0 <= early <= external and all(b <= last or a >= last for a, b in reads),
            "invalid output handoff")
    if activity is not None:
        require(not activity, "expected fresh activity counters")
        activity.update(stats["activity"])
    return dict(launches=1, calls=len(calls), logical_macs=logical,
                start=wall["start_cycle"], ready=last, elapsed=wall["cycles"],
                outside_calls=external, internal_download=early, terminal=terminal,
                trailing_download=reads[-1][1]-last, pure_wait=net["idle_page_wait_cycles"],
                net=net["cycles"], mxm_slots=net["mxm_slot_cycles"], vxm_slots=net["vxm_slot_cycles"],
                all_mxm=stats["all_mxms_compute_cycles"], mxm_vxm=stats["mxm_vxm_compute_cycles"])


def _window(total, units, cycles):
    require(cycles > 0, "empty row execution window")
    return dict(cycles=cycles, mxm=total["mxm_slots"]/(units["mxms"]*cycles),
                vxm=total["vxm_slots"]/(units["vxm_slots"]*cycles),
                useful_mac=total["logical_macs"]/(units["mxms"]*units["macs_per_mxm_cycle"]*cycles))


def combined(samples, units):
    """Combine slot counts, never average percentages of unequal windows."""
    require(samples and samples[-1]["terminal"], "incomplete row execution")
    total = Counter()
    for record in samples:
        require(record["elapsed"] == record["outside_calls"] + record["pure_wait"] + record["net"]
                and record["elapsed"] == record["ready"] - record["start"], "inconsistent clocks")
        total.update({k: v for k, v in record.items() if k not in ("start", "ready", "terminal")})
    diagnostic = samples[-1]["trailing_download"]
    intermediate = sum(s["trailing_download"] for s in samples if not s["terminal"])
    previous = total["trailing_download"] - diagnostic - intermediate

    return dict(source="runtime.pipeline.csv", clock="serialized device cycles, excludes host wall time",
                units=units, counts=dict(total), required_tail_handoffs=intermediate,
                terminal_downloads_before_last=previous, diagnostic_readback=diagnostic,
                input_to_output_ready=_window(total, units, total["elapsed"] + intermediate + previous),
                independent_stripes=_window(total, units, total["elapsed"] + intermediate),
                compute_window=_window(total, units, total["net"]))


def combined_activity(launches):
    """Disjoint physical cycle totals from the same evidence as the two windows."""
    total = Counter()
    require(launches, "empty activity report")
    for launch in launches:
        a, t = launch["activity"], launch["timing"]
        require(all(type(v) is int and v >= 0 for v in a.values()) and
                a["mxm_only"] + a["vxm_only"] + a["simultaneous"] + a["neither_net"] == t["net"] and
                a["simultaneous"] == t["mxm_vxm"] and a["pure_wait"] == t["pure_wait"],
                "activity differs from the device windows")
        require(a["dma_with_arithmetic"] + a["dma_with_pure_wait"] + a["dma_with_neither_net"]
                == a["dma_in_flight"] and a["dma_with_pure_wait"] <= a["pure_wait"] and
                a["dma_with_arithmetic"] <= t["net"] - a["neither_net"] and
                a["dma_with_neither_net"] <= a["neither_net"], "invalid DMA overlap")
        total.update(a)
    return dict(total)


def fixed_work_bounds(launches, units):
    """Optimistic arithmetic limits for these issued slots and serial launches.

    A new division of work can change both counts. Ignore dependencies,
    issue restrictions and data transfers. Round each launch independently
    so one launch cannot borrow an idle slot from another.
    """
    mxms, vxms = units["mxms"], units["vxm_slots"]
    require(launches and all(type(n) is int and n > 0 for n in (mxms, vxms)),
            "expected launches and positive capacities")
    sums = Counter()
    groups = {}
    for item in launches:
        role, t = item["role"], item["timing"]
        require(isinstance(role, str) and role, "missing row stage")
        x, v, cycles = t["mxm_slots"], t["vxm_slots"], t["net"]
        require(all(type(n) is int and n >= 0 for n in (x, v, cycles))
                and 0 < x + v and x <= cycles * mxms and v <= cycles * vxms,
                "invalid slot counts for launch")
        m, a = (x + mxms - 1) // mxms, (v + vxms - 1) // vxms
        counts = dict(min_cycles=max(m, a), mxm_slots=x, vxm_slots=v,
                      mxm_min_cycles=m, vxm_min_cycles=a)
        groups.setdefault(role, Counter()).update(counts)
        sums.update(counts)

    def ratios(c):
        return dict(c, max_net_mxm=c["mxm_slots"] / (mxms * c["min_cycles"]),
                    max_net_vxm=c["vxm_slots"] / (vxms * c["min_cycles"]))

    return {"scope": "fixed arithmetic slots per serialized launch, ignores all other constraints",
            "aggregate": ratios(sums), "stages": {role: ratios(c) for role, c in groups.items()}}


def stage_timing(launches, units):
    """Assign every serialized cycle to its producer exactly once.

    A launch may hold several resident calls. Its internal output transfers
    are already inside elapsed. Charge all *trailing* transfers to the
    producer except the final diagnostic readback. Never add the observed
    DMA intervals, which can overlap any of the three partitions.
    """
    samples = [item["timing"] for item in launches]
    expected = combined(samples, units)
    buckets = {}
    for i, item in enumerate(launches):
        role = item["role"]
        require(isinstance(role, str) and role, "missing row stage")
        buckets.setdefault(role, []).append((i, item))
    result = {}
    for role, group in buckets.items():
        counts = Counter()
        for i, item in group:
            t = item["timing"]
            counts.update({k: v for k, v in t.items() if k not in ("start", "ready", "terminal")})
            if i + 1 < len(samples):
                counts["handoff_after_ready"] += t["trailing_download"]
        span = counts["elapsed"] + counts["handoff_after_ready"]
        result[role] = dict(
            launches=counts["launches"], calls=counts["calls"],
            input_and_setup=counts["outside_calls"] - counts["internal_download"],
            output_transfers=counts["internal_download"] + counts["handoff_after_ready"],
            pure_wait=counts["pure_wait"], logical_macs=counts["logical_macs"],
            mxm_slots=counts["mxm_slots"], vxm_slots=counts["vxm_slots"],
            all_mxm=counts["all_mxm"],
            activity=combined_activity([item for _, item in group]),
            input_to_output_ready=_window(counts, units, span),
            compute_window=_window(counts, units, counts["net"]))
    for key in ("input_to_output_ready", "compute_window"):
        require(sum(s[key]["cycles"] for s in result.values()) == expected[key]["cycles"],
                "stage totals differ from the global window")
    return result
