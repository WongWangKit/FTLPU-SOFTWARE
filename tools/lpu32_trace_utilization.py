"""Measure active MXM compute and non-bypass VXM slots over a CModel cold-run interval."""
import argparse
import csv
import json
import re
from pathlib import Path


def measure(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "passed":
        raise ValueError(f"No accepted execution in {folder}")
    if "compute_utilization" in summary:
        previous = summary["compute_utilization"]
        return measure_model_compute(folder, summary["runtime"]["output_ready_cycle"],
                                     previous["mxms_per_hemisphere"], previous["macs_per_mxm_cycle"],
                                     previous["logical_macs_by_op"])
    if "hash_columns" in summary and "steps" in summary:
        stages = []
        for stage in summary["steps"]:
            count = 0
            bindings = (folder / f"pos{stage['position']}").glob("binding*/timing.csv")
            for timing in sorted(bindings):
                with timing.open(newline="") as src:
                    item, = (r for r in csv.DictReader(src) if r["mode"] == "table")
                with (timing.parent / "table/runtime.pipeline.csv").open(newline="") as src:
                    resources = {r["resource"] for r in csv.DictReader(src)}
                if "C2C.TableLookup" not in resources or any(r.startswith(("MXM.", "VXM.")) for r in resources):
                    raise ValueError(f"Expected a pure lookup ingress trace at {timing.parent}")
                count += int(item["table_rows"])
                stages.append(dict(position=stage["position"], binding=timing.parent.name,
                                   cycles=int(item["ingress_cycles"]), rows=int(item["table_rows"])))
            if count != stage["tokens"] * summary["hash_columns"]:
                raise ValueError("Ingress trace did not cover every lookup")
        return dict(period_cycles=sum(s["cycles"] for s in stages), mxm=0., vxm=0.,
                    scope="Indexed DMA ingress only", stages=stages)
    if "stage_intervals" in summary and "icu" in summary:
        stages = {}
        for name, (start, end) in summary["stage_intervals"].items():
            directory = folder / name
            if not (directory / "summary.json").is_file():
                directory = Path(summary["icu"][name]).parent
            item = measure(directory)
            assert 0 < item["period_cycles"] <= end-start
            stages[name] = item
        return aggregate(stages, summary["timing"]["trace_end_exclusive"])
    times = summary.get("timing", {})
    if {"scoring","selection","normalization"} <= times.keys():
        stages = {name: measure_trace(path,times[name]["cold_cycles_through_compute"])
                  for name,path in (("scoring",folder),("normalization",folder/"normalize"))}
        with (folder/"select/runtime.pipeline.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        execute, = (r for r in rows if r["resource"]=="RCU.Execute" and "ROUTE_SELECT" in r["detail"])
        duration = int(execute["end"])-int(execute["start"])
        assert duration==times["selection"]["execution_cycles"] and duration>0
        assert all(not r["resource"].startswith(("MXM.","VXM.")) for r in rows)
        end = max(int(r["end"]) for r in rows)
        stages["selection"] = dict(period_cycles=end, active=dict.fromkeys(stages["scoring"]["active"],0),
                                   compute_window=dict(cycles=duration,mxm=0.,vxm=0.), mxm=0.,vxm=0.)
        return aggregate(stages,end+sum(times[n]["trace_end_exclusive"] for n in ("scoring","normalization")))
    return measure_trace(folder,times.get("cold_cycles_through_compute"))


def aggregate(stages, trace_end):
    total = sum(item["period_cycles"] for item in stages.values())
    active = {unit: sum(item["active"][unit] for item in stages.values())
              for unit in next(iter(stages.values()))["active"]}
    no_wait_cycles=sum(v["compute_window"]["cycles"] for v in stages.values())
    no_wait={u:sum(v["compute_window"][u]*v["compute_window"]["cycles"] for v in stages.values())/no_wait_cycles for u in ("mxm","vxm")}
    return dict(period_cycles=total, active=active, compute_window=dict(cycles=no_wait_cycles,**no_wait),
                mxm=sum(count for key,count in active.items() if key.startswith("MXM"))/(2*total),
                vxm=sum(count for key,count in active.items() if key.startswith("VXM"))/(8*total),
                timeline_with_all_readbacks=trace_end, stages=stages)


def measure_trace(folder,limit,*,mxms_per_hemisphere=1):
    if limit is None:
        # Multi-invocation traces can include an intermediate index store.
        # Keep it in the wall-clock interval, cut at the last invocation end.
        with (folder / "runtime.pipeline.csv").open(newline="") as stream:
            limit = max(int(r["end"]) + (int(r["outer_count"])-1)*int(r["outer_interval"])
                        + (int(r["inner_count"])-1)*int(r["inner_interval"])
                        for r in csv.DictReader(stream) if r["resource"]=="Session.Invocation")
    mxms = [f"MXM.{side}{index}.Compute" for side in ("E","W") for index in range(mxms_per_hemisphere)]
    units = {name: bytearray(limit) for name in [*mxms, *(f"VXM.C{i}" for i in range(8))]}
    invocation = bytearray(limit)
    page_wait = bytearray(limit)
    masks = {**units, "Session.Invocation":invocation, "ICU.PageReadyWait":page_wait}
    with (folder / "runtime.pipeline.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["resource"]
            if name not in masks:
                if re.fullmatch(r"MXM\.[EW]\d+\.Compute|VXM\.C\d+", name):
                    raise ValueError(f"Compute resource outside configured topology: {name}")
                continue
            start, end = int(row["start"]), int(row["end"])
            if start >= limit:
                continue
            if name.startswith("VXM"):
                if "chain_depth=" not in row["detail"]:
                    raise ValueError("Expected mirrored VXM trace")
                if row["detail"].split()[0].lower() in ("bypass", "nop", "noop"):
                    continue
            width = end - start
            n, step = int(row["inner_count"]), int(row["inner_interval"])
            for j in range(int(row["outer_count"])):
                base = start + j * int(row["outer_interval"])
                first = int(bool(int(row["skip_first"])) and j == 0)
                if base >= limit:
                    break
                if first >= n:
                    continue
                if step <= width:
                    a, b = base + first*step, min(limit, base+(n-1)*step+width)
                    if b > a:
                        masks[name][a:b] = b"\x01"*(b-a)
                else:
                    for i in range(first, n):
                        a = base + i*step
                        if a >= limit:
                            break
                        b = min(limit, a+width)
                        masks[name][a:b] = b"\x01"*(b-a)
    active = {key: data.count(1) for key,data in units.items()}
    # Consecutive useful issues, measured after all runtime stalls. Exclude
    # bypass and the idle intervals before the first and after the last issue.
    vxm_runs = {}
    for name, mask in units.items():
        if not name.startswith("VXM.") or not active[name]:
            continue
        count = longest = largest_gap = 0
        previous_end = None
        for run in re.finditer(b"\x01+", mask):
            count += 1
            longest = max(longest, run.end() - run.start())
            if previous_end is not None:
                largest_gap = max(largest_gap, run.start() - previous_end)
            previous_end = run.end()
        vxm_runs[name] = dict(count=count, longest_cycles=longest, longest_internal_gap_cycles=largest_gap)
    issue_bits={k:int.from_bytes(v,"little") for k,v in units.items()}
    any_fu=0
    for bits in issue_bits.values():
        any_fu |= bits
    in_session=int.from_bytes(invocation,"little")
    # Keep DDR overlap with arithmetic. Subtract only reported page waits
    # during which all measured compute slots were idle.
    idle_page_wait=in_session & int.from_bytes(page_wait,"little") & ~any_fu
    live=in_session & ~idle_page_wait
    duration=live.bit_count()
    if not duration:
        raise ValueError(f"No measured invocation cycles in {folder}")
    compute_window=dict(cycles=duration,invocation_cycles=in_session.bit_count(),
                        idle_page_wait_cycles=idle_page_wait.bit_count(),
                        outside_invocation_cycles=limit-in_session.bit_count())
    for key,capacity in (("MXM",len(mxms)),("VXM",8)):
        count=sum((bits & live).bit_count() for name,bits in issue_bits.items() if name.startswith(key))
        compute_window[key.lower()]=count/(capacity*duration)
    simultaneous = issue_bits[mxms[0]]
    for name in mxms[1:]:
        simultaneous &= issue_bits[name]
    return dict(period_cycles=limit, active=active, vxm_issue_runs=vxm_runs, compute_window=compute_window,
                all_mxms_compute_cycles=simultaneous.bit_count(),
                mxm=sum(v for k,v in active.items() if k.startswith("MXM"))/(len(mxms)*limit),
                vxm=sum(v for k,v in active.items() if k.startswith("VXM"))/(8*limit))


def measure_model_compute(folder, output_ready_cycle, mxms_per_hemisphere, macs_per_mxm_cycle,
                          logical_macs_by_op):
    """Record runtime slot occupancy and logical model MACs per available peak MAC."""
    if macs_per_mxm_cycle < 1 or mxms_per_hemisphere < 1 or any(v < 0 for v in logical_macs_by_op.values()):
        raise ValueError("invalid MXM capacity or logical MAC count")
    usage = measure_trace(folder, output_ready_cycle, mxms_per_hemisphere=mxms_per_hemisphere)
    active = usage["active"]
    mxm_count = sum(key.startswith("MXM.") for key in active)
    useful_macs = sum(logical_macs_by_op.values())
    available_macs = mxm_count * macs_per_mxm_cycle * output_ready_cycle
    issued_compute = sum(n for key, n in active.items() if key.startswith("MXM."))
    issued_macs = issued_compute * macs_per_mxm_cycle
    if useful_macs > issued_macs:
        raise ValueError(f"Logical MAC count exceeds issued MXM capacity in {folder}")
    usage.update(source="runtime.pipeline.csv", window="first_input_to_output_ready",
                 mxms_per_hemisphere=mxms_per_hemisphere, mxm_count=mxm_count,
                 vxm_control_slots=sum(key.startswith("VXM.") for key in active),
                 macs_per_mxm_cycle=macs_per_mxm_cycle, logical_macs_by_op=logical_macs_by_op,
                 logical_macs=useful_macs, available_peak_macs=available_macs,
                 issued_peak_macs=issued_macs,
                 mxm_useful_fraction_when_issued=useful_macs/issued_macs if issued_macs else None,
                 mxm_useful_mac_utilization=useful_macs/available_macs)
    return usage


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="+",type=Path)
    args=parser.parse_args()
    for folder in args.folders:
        record=measure(folder)
        (folder/"fu_utilization.json").write_text(json.dumps(record,indent=2)+"\n")
        print(folder,record["period_cycles"],record["mxm"],record["vxm"],flush=True)
