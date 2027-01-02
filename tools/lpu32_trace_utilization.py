"""Measure active MXM compute and non-bypass VXM slots over a CModel cold-run interval."""
import argparse
import csv
import json
import re
from pathlib import Path

# Runtime VXM.C<n> events report SL0 arithmetic stages, one per physical ALU.
# NVX3 also reports eight independently issued VXM.SFU<n> resources.
LPU32_VXM_SLOTS = 24


def vxm_bypass(detail):
    if re.search(r"(?:^|\s)native arithmetic ", detail):
        return False
    # A stitched trace may prefix the opcode with one or more stage names.
    prefix, marker, _ = detail.partition(" chain_depth=")
    fields = prefix.split()
    if not marker or not fields:
        raise ValueError(f"Missing VXM opcode in {detail!r}")
    return fields[-1].lower() in ("bypass", "nop", "noop")


def occupancy_window(active, start, end):
    cycles = end - start
    if cycles <= 0:
        raise ValueError(f"Empty input-to-output interval [{start}, {end})")
    rates = {}
    for kind in ("MXM", "VXM"):
        counts = [v for unit, v in active.items() if unit.startswith(kind + ".")]
        rates[kind.lower()] = sum(counts) / (len(counts) * cycles)
    return dict(start_cycle=start, end_cycle_exclusive=end, cycles=cycles, **rates)


def measure(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "passed":
        raise ValueError(f"No accepted execution in {folder}")
    if "compute_utilization" in summary:
        previous = summary["compute_utilization"]
        return measure_model_compute(folder, summary["runtime"]["output_ready_cycle"],
                                     previous["mxms_per_hemisphere"], previous["macs_per_mxm_cycle"],
                                     previous["logical_macs_by_op"], vxm_slots=previous.get("vxm_control_slots", 8),
                                     sfu_slots=previous.get("sfu_slots",0))  # Legacy summaries.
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
        cycles=sum(s["cycles"] for s in stages)
        active=dict.fromkeys(["MXM.E0.Compute", "MXM.W0.Compute", *(f"VXM.C{i}" for i in range(16)), *(f"VXM.SFU{i}" for i in range(8))], 0)
        return dict(period_cycles=cycles, mxm=0., vxm=0., active=active,
                    input_to_output_ready=occupancy_window(active,0,cycles),
                    compute_window=dict(cycles=0,mxm=None,vxm=None),
                    scope="Indexed DMA ingress only", stages=stages)
    if "stage_intervals" in summary and "icu" in summary:
        stages = {}
        intervals = sorted(summary["stage_intervals"].items(), key=lambda item: item[1][0])
        previous_end = 0
        for name, (start, end) in intervals:
            directory = folder / name
            if not (directory / "summary.json").is_file():
                directory = Path(summary["icu"][name]).parent
            item = measure(directory)
            if start < previous_end or not (0 < item["input_to_output_ready"]["end_cycle_exclusive"] <= end-start):
                raise ValueError(f"Invalid sequential stage interval for {name}: [{start}, {end})")
            stages[name] = item
            previous_end = end
        first, (first_start, _) = intervals[0]
        last, (last_start, _) = intervals[-1]
        window = (first_start + stages[first]["input_to_output_ready"]["start_cycle"],
                  last_start + stages[last]["input_to_output_ready"]["end_cycle_exclusive"])
        return aggregate(stages, summary["timing"]["trace_end_exclusive"], window)
    times = summary.get("timing", {})
    if {"scoring","selection","normalization"} <= times.keys():
        stages = {name: measure_trace(path,times[name]["cold_cycles_through_compute"],cold_duration=True)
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
        intervals = summary.get("combined_stage_intervals")
        norm_start = intervals["normalization"][0] if intervals else times["scoring"]["trace_end_exclusive"] + end
        scoring_start = intervals["scoring"][0] if intervals else 0
        window = (scoring_start + stages["scoring"]["input_to_output_ready"]["start_cycle"],
                  norm_start + stages["normalization"]["input_to_output_ready"]["end_cycle_exclusive"])
        return aggregate(stages,norm_start+times["normalization"]["trace_end_exclusive"],window)
    cold = times.get("cold_cycles_through_compute")
    return measure_trace(folder,cold,cold_duration=cold is not None)


def aggregate(stages, trace_end, ready_interval=None):
    total = sum(item["period_cycles"] for item in stages.values())
    if not stages:
        raise ValueError("No stages to aggregate")
    units = next(iter(stages.values()))["active"].keys()
    if any(item["active"].keys() != units for item in stages.values()):
        raise ValueError("Compute topology differs between stages")
    active = {unit: sum(item["active"][unit] for item in stages.values()) for unit in units}
    periods = occupancy_window(active, 0, total)
    no_wait_cycles=sum(v["compute_window"]["cycles"] for v in stages.values())
    windows = [v["compute_window"] for v in stages.values() if v["compute_window"]["cycles"]]
    no_wait={u:sum(w[u]*w["cycles"] for w in windows)/no_wait_cycles if no_wait_cycles else None for u in ("mxm","vxm")}
    # Legacy callers with only per-stage cold periods cannot determine the
    # final diagnostic readback from the end of the stitched trace.
    wall = occupancy_window(active,*ready_interval) if ready_interval is not None else None
    return dict(period_cycles=total, active=active, compute_window=dict(cycles=no_wait_cycles,**no_wait),
                input_to_output_ready=wall,
                mxm=periods["mxm"], vxm=periods["vxm"],
                timeline_with_all_readbacks=trace_end, stages=stages)


def measure_trace(folder,limit,*,mxms_per_hemisphere=1,vxm_slots=LPU32_VXM_SLOTS,cold_duration=False,
                  trace_name="runtime.pipeline.csv", sfu_slots=None, collect_activity=False):
    if sfu_slots is None:
        sfu_slots = 8 if vxm_slots == 24 else 0
    input_markers = {"C2C.HostInput", "C2C.TableLookup", "C2C.StatePageIn"}
    if limit is None:
        # Multi-invocation traces can include an intermediate index store.
        # A pure DMA stage completes on its final ingress event instead.
        last_invocation = last_ingress = 0
        with (folder / trace_name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                resource = row["resource"]
                if resource != "Session.Invocation" and resource not in input_markers:
                    continue
                end = int(row["end"]) + sum((int(row[k+"_count"])-1)*int(row[k+"_interval"])
                                            for k in ("inner","outer"))
                if resource == "Session.Invocation":
                    last_invocation = max(last_invocation,end)
                else:
                    last_ingress = max(last_ingress,end)
        limit = last_invocation or last_ingress
        if not limit:
            raise ValueError(f"No invocation or input transfers in {folder}")
    mxms = [f"MXM.{side}{index}.Compute" for side in ("E","W") for index in range(mxms_per_hemisphere)]
    if sfu_slots < 0 or sfu_slots >= vxm_slots:
        raise ValueError("SFU count must be smaller than total VXM slots")
    units = {name: bytearray(limit) for name in [*mxms,
             *(f"VXM.C{i}" for i in range(vxm_slots - sfu_slots)),
             *(f"VXM.SFU{i}" for i in range(sfu_slots))]}
    invocation = bytearray(limit)
    page_wait = bytearray(limit)
    masks = {**units, "Session.Invocation":invocation, "ICU.PageReadyWait":page_wait}
    prefetch_names = {"C2C.E.Prefetch", "C2C.W.Prefetch"}
    if collect_activity:
        dma = bytearray(limit)
        # A striped page or a second in-flight request may cover the same
        # physical ticks. Union intervals, even across hemispheres.
        masks.update({name: dma for name in prefetch_names})
        observed = missing = 0
    first_input = None
    with (folder / trace_name).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["resource"]
            if name == "Session.Invocation" or name in input_markers:
                event_start = int(row["start"])
                first_input = event_start if first_input is None else min(first_input,event_start)
            if name not in masks:
                if re.fullmatch(r"MXM\.[EW]\d+\.Compute|VXM\.(?:C|SFU)\d+", name):
                    raise ValueError(f"Compute resource outside configured topology: {name}")
                continue
            start, end = int(row["start"]), int(row["end"])
            if collect_activity and name in prefetch_names:
                if start >= limit:
                    continue
                # Reservation start and first DMA issue may differ. A stitched
                # trace can also have a different origin from the runtime.
                fields = dict(t.split("=", 1) for t in row["detail"].split() if "=" in t)
                if "first_dma_cycle" not in fields:
                    missing += 1
                    continue
                issue = int(fields["first_dma_cycle"])
                ready = int(fields.get("transport_ready", "-1"))
                if not 0 <= issue < ready or ready-issue > end:
                    raise ValueError("invalid physical DMA interval")
                start = end - (ready-issue)
                observed += 1
            if start >= limit:
                continue
            if name.startswith("VXM") and vxm_bypass(row["detail"]):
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
    if first_input is None:
        raise ValueError(f"No invocation or input transfers in {folder}")
    if cold_duration and first_input:
        # Stage summaries store elapsed cold cycles, while the trace uses
        # absolute coordinates. Most stage traces start at cycle zero.
        result = measure_trace(folder,first_input+limit,mxms_per_hemisphere=mxms_per_hemisphere,
                               vxm_slots=vxm_slots,trace_name=trace_name,sfu_slots=sfu_slots,
                               collect_activity=collect_activity)
        wall = result["input_to_output_ready"]
        result.update(period_cycles=limit,mxm=wall["mxm"],vxm=wall["vxm"])
        result["compute_window"]["outside_invocation_cycles"] -= first_input
        return result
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
    if not duration and any(active.values()):
        raise ValueError(f"Active FU cycles without a measured invocation in {folder}")
    compute_window=dict(cycles=duration,invocation_cycles=in_session.bit_count(),
                        idle_page_wait_cycles=idle_page_wait.bit_count(),
                        outside_invocation_cycles=limit-in_session.bit_count())
    for key,capacity in (("MXM",len(mxms)),("VXM",vxm_slots)):
        count=sum((bits & live).bit_count() for name,bits in issue_bits.items() if name.startswith(key))
        compute_window[key.lower()+"_slot_cycles"]=count
        compute_window[key.lower()]=count/(capacity*duration) if duration else None
    total_window = occupancy_window(active,first_input,limit)
    if sfu_slots:
        for name, prefix, slots in (("alu", "VXM.C", vxm_slots-sfu_slots), ("sfu", "VXM.SFU", sfu_slots)):
            data = [bits for key,bits in issue_bits.items() if key.startswith(prefix)]
            for window, counts in ((compute_window, [(bits & live).bit_count() for bits in data]),
                                   (total_window, [bits.bit_count() for bits in data])):
                window[name+"_slot_cycles"]=sum(counts)
                window[name]=sum(counts)/(window["cycles"]*slots) if window["cycles"] else None
    mxm_busy = vxm_busy = 0
    for name, bits in issue_bits.items():
        if name.startswith("MXM."):
            mxm_busy |= bits
        else:
            vxm_busy |= bits
    simultaneous = issue_bits[mxms[0]]
    for name in mxms[1:]:
        simultaneous &= issue_bits[name]
    vector_masks = [v for k,v in units.items() if k.startswith("VXM.")]
    histogram = {}
    split = {}
    for row in zip(*vector_masks):
        busy = sum(row)
        histogram[busy] = histogram.get(busy,0)+1
        if sfu_slots and busy:
            functions = sum(row[-sfu_slots:])
            key = f"{busy-functions}+{functions}"
            split[key] = split.get(key,0)+1
    extra = {}
    if collect_activity:
        # In-flight intervals include internal stalls. They describe overlap
        # with recorded DMA, not bus occupancy or theoretical bandwidth.
        pending = int.from_bytes(dma, "little") & in_session
        extra["activity"] = dict(
            mxm_only=(mxm_busy & ~vxm_busy & live).bit_count(),
            vxm_only=(vxm_busy & ~mxm_busy & live).bit_count(),
            simultaneous=(mxm_busy & vxm_busy & live).bit_count(),
            neither_net=(live & ~any_fu).bit_count(),
            pure_wait=idle_page_wait.bit_count(),
            observed_prefetch_records=observed, unmarked_prefetch_records=missing,
            dma_in_flight=pending.bit_count(),
            dma_with_arithmetic=(pending & any_fu).bit_count(),
            dma_with_pure_wait=(pending & idle_page_wait).bit_count(),
            dma_with_neither_net=(pending & live & ~any_fu).bit_count())
    return dict(period_cycles=limit, active=active, vxm_issue_runs=vxm_runs, compute_window=compute_window,
                vxm_simultaneous_slots=histogram, vxm_alu_sfu_cycles=split,
                vxm_compute_cycles=vxm_busy.bit_count(),
                vxm_with_mxm_cycles=(mxm_busy & vxm_busy).bit_count(),
                vxm_without_mxm_cycles=(vxm_busy & ~mxm_busy).bit_count(),
                input_to_output_ready=total_window, **extra,
                all_mxms_compute_cycles=simultaneous.bit_count(),
                mxm_vxm_compute_cycles=(mxm_busy & vxm_busy & in_session).bit_count(),
                mxm=sum(v for k,v in active.items() if k.startswith("MXM"))/(len(mxms)*limit),
                vxm=sum(v for k,v in active.items() if k.startswith("VXM"))/(vxm_slots*limit))


def net_mxm_budget(usage, minimum_percent):
    """Gate the measured device window using integer slot cycles, without rounding a percentage."""
    window = usage["compute_window"]
    cycles, capacity = window["cycles"], usage["mxm_count"]
    busy = window["mxm_slot_cycles"]
    if (not isinstance(minimum_percent, int) or not 1 <= minimum_percent <= 100
            or min(cycles, capacity) <= 0 or not 0 <= busy <= capacity * cycles):
        raise ValueError("invalid net MXM target, duration or slot count")
    budget = busy * 100 // (capacity * minimum_percent)
    return dict(net_target=minimum_percent / 100, meets_net_target=cycles <= budget,
                max_net_cycles=budget, excess_net_cycles=max(0, cycles - budget),
                net_useful_mac_utilization=usage["logical_macs"] /
                (capacity * usage["macs_per_mxm_cycle"] * cycles))


def measure_model_compute(folder, output_ready_cycle, mxms_per_hemisphere, macs_per_mxm_cycle,
                          logical_macs_by_op, *, vxm_slots=LPU32_VXM_SLOTS, sfu_slots=None):
    """Record runtime slot occupancy and logical model MACs per available peak MAC."""
    if sfu_slots is None:
        sfu_slots = 8 if vxm_slots == 24 else 0
    if macs_per_mxm_cycle < 1 or mxms_per_hemisphere < 1 or any(v < 0 for v in logical_macs_by_op.values()):
        raise ValueError("invalid MXM capacity or logical MAC count")
    usage = measure_trace(folder, output_ready_cycle, mxms_per_hemisphere=mxms_per_hemisphere,
                          vxm_slots=vxm_slots,sfu_slots=sfu_slots)
    active = usage["active"]
    mxm_count = sum(key.startswith("MXM.") for key in active)
    useful_macs = sum(logical_macs_by_op.values())
    wall = usage["input_to_output_ready"]
    available_macs = mxm_count * macs_per_mxm_cycle * wall["cycles"]
    usage.update(period_cycles=wall["cycles"], mxm=wall["mxm"], vxm=wall["vxm"])
    usage["compute_window"]["outside_invocation_cycles"] -= wall["start_cycle"]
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
    if sfu_slots:
        usage["sfu_slots"]=sfu_slots
    return usage


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="+",type=Path)
    args=parser.parse_args()
    for folder in args.folders:
        record=measure(folder)
        (folder/"fu_utilization.json").write_text(json.dumps(record,indent=2)+"\n")
        print(folder,record["period_cycles"],record["mxm"],record["vxm"],flush=True)
        print(json.dumps({key:record[key] for key in ("input_to_output_ready","compute_window")}),flush=True)
