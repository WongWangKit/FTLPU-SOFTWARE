"""Create small, auditable views of the six measured invocations.

Use h3_block_evidence.py first. Only read the raw traces that match its report.
All absolute times use half-open intervals starting at the first input.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from h3_block_bindings import bindings, check_resident_views
from h3_block_link import ddr_column_extent
from h3_block_evidence import (
    STAGES,
    MXM,
    VXM,
    emit_intervals,
    fields,
    load,
    records,
    require,
    sha,
    vxm_bypass,
    write_index,
)


def pages(name, path, row, segment):
    """Attribute delays to late arrivals, including shared release stops."""
    begin, t = row["begin"], row["timing"]
    start, size = begin + t["input"], t["invocation"]
    mxm, vxm, wait = [np.zeros(size, dtype=bool) for _ in range(3)]
    observed = {}
    for r in records(path):
        k = r["resource"]
        if k == "C2C.E.Prefetch":
            f = fields(r["detail"])
            b = int(f["bindings"])
            require(b not in observed, "non-unique binding")
            observed[b] = int(r["start"]) + begin, int(r["end"]) + begin, int(f["stop_cycle"])
        elif k in MXM or k in VXM or k == "ICU.PageReadyWait":
            if k in VXM and vxm_bypass(r["detail"]):
                continue
            signal = mxm if k in MXM else vxm if k in VXM else wait
            for a, b in emit_intervals(r):
                require(t["input"] <= a < b <= t["ready"], "activity outside invocation")
                signal[a - t["input"] : b - t["input"]] = True
    plan, used = {}, []
    for line in segment.splitlines():
        if "executable page plan:" in line:
            f = fields(line)
            plan[int(f["binding"])] = int(f["physical_bytes"])
        if "executable page complete:" in line:
            used.append({k: int(v) for k, v in fields(line).items()})
    require(len(plan) == row["pages"] == len(used) == len(observed), "lease count")
    predicted = np.zeros_like(wait)
    details = []
    hold, previous = 0, start
    for record in used:
        b = record["binding"]
        first, ready, stop = observed.pop(b)
        require(
            previous <= first < ready
            and first == record["actual_start"]
            and ready == record["transport_ready"],
            "unmatched transfer",
        )
        limit = start + stop + hold
        cost = max(0, ready - limit)
        predicted[limit - start : limit - start + cost] = True
        region = slice(first - start, ready - start)
        details.append(
            dict(
                package=name,
                binding=b,
                bank=record["bank"],
                physical_bytes=plan.pop(b),
                dma_begin=first,
                transport_ready=ready,
                transfer_cycles=ready - first,
                logical_stop=stop,
                remaining_needed_at=limit,
                additional_wait=cost,
                transfer_and_mxm=int(mxm[region].sum()),
                transfer_and_vxm=int(vxm[region].sum()),
                transfer_and_either=int((mxm[region] | vxm[region]).sum()),
            )
        )
        hold += cost
        previous = ready
    require(
        np.array_equal(predicted, wait)
        and not ((mxm | vxm) & wait).any()
        and hold == t["pure_wait"]
        and int((mxm & vxm).sum()) == t["simultaneous"],
        "page hold reconstruction",
    )
    return details


def links(path, spec, rows, earlier):
    """Check byte-plane address reuse and full logical column coverage."""
    name = spec["name"]
    r = rows[name]
    writes, reads = set(), defaultdict(lambda: [set(), set()])
    for part in records(path):
        addresses = {int(part["ddr_address"]) + 320 * i for i in range(int(part["words"]))}
        if part["direction"] == "store":
            require(not writes.intersection(addresses), "duplicate store")
            writes.update(addresses)
        else:
            cell = reads[int(part["binding"])][int(part["hemisphere"])]
            require(part["direction"] == "load" and not cell.intersection(addresses), "duplicate load")
            cell.update(addresses)
    covered = defaultdict(Counter)
    details = []
    for edge in spec["bindings"]:
        src = STAGES[edge["source"]["package"]]
        v = edge["view"]
        index, first, width = v["binding_index"], v["source_offset"], v["shape"][1]
        real_width = min(5376 - first, width)
        physical = ddr_column_extent(first, width)
        ready = rows[src]["begin"] + rows[src]["timing"]["end"]
        left, right = reads.pop(index)
        require(
            ready <= r["begin"]
            and left == right
            and left <= earlier[src]
            and len(left) == physical * (4 if v["dtype"] == "f32" else 2),
            "uncommitted DDR source",
        )
        covered[src].update(range(first, first + real_width))
        details.append(
            dict(
                producer=src,
                consumer=name,
                binding=index,
                dtype=v["dtype"],
                first_column=first,
                channels=real_width,
                physical_channels=physical,
                committed=ready,
                consumer_begin=r["begin"],
                east_vectors=len(left),
                west_vectors=len(right),
            )
        )
    require(not reads and len(writes) == r["transfers"]["store_words"], "unhandled address")
    for counts in covered.values():
        require(counts == Counter(range(5376)), "missing or repeated logical channel")
    earlier[name] = writes
    return details


def resident_links(folder, spec, rows, history, package, segment):
    """Trace each edge through linked source and destination physical words."""
    name = spec["name"]
    transfer = check_resident_views(folder, segment, spec, history, package)
    require(transfer == rows[name]["transfers"], f"resident handoff changed for {name}")
    incoming, _ = bindings(folder / "task0" / "actual.runtime.ftlpu")
    views = []
    input_edges = spec.get("input_reuse", [])
    for pos, edge in enumerate(spec["bindings"] + input_edges):
        retained = pos >= len(spec["bindings"])
        view = edge["view"]
        source = STAGES[edge["package"] if retained else edge["source"]["package"]]
        slot = view["binding_index"]
        desc = incoming[slot]
        first_row, first_column = divmod(view["source_offset"], 5376)
        height, width = desc.shape
        producer = rows[source]
        ready = producer["begin"] + producer["timing"]["input"] if retained else producer["output_ready"]
        count = desc.count * len(desc.slices)
        require(ready <= rows[name]["begin"], "read before producer completed")
        views.append(dict(
            producer=source + (".input" if retained else ""), consumer=name, argument=view["logical_argument"],
            binding=slot, dtype=view["dtype"], first_row=first_row, rows=height,
            first_column=first_column, channels=min(width, 5376 - first_column),
            physical_channels=desc.count * 320 // height, committed=ready,
            consumer_begin=rows[name]["begin"], side_mask=desc.mask, bank=desc.bank,
            slices=" ".join(map(str, desc.slices)), base_row=desc.base, stride=desc.stride,
            east_vectors=count if desc.mask & 1 else 0,
            west_vectors=count if desc.mask & 2 else 0,
        ))
    require(sum(v["east_vectors"] + v["west_vectors"] for v in views)
            == transfer["matched_resident_words"] + transfer.get("retained_planes", 0), "incorrect SRAM coverage")
    return views


def export(run, metrics, out):
    data = load(metrics)
    rows = data["packages"]
    resident = data.get("transport") == "sram"
    manifest = run.parent / "launch.json"
    require(sha(manifest) == data["execution"]["manifest"], "different run")
    logs = (run / "run.log").read_text().split("sxm_architecture=fifo")[1:]
    phases, transfers, consumers, prior = [], [], [], {}
    cursor = 0
    for name, spec, segment in zip(STAGES, load(manifest)["parts"], logs, strict=True):
        r = rows[name]
        t = r["timing"]
        trace = run / name / "runtime.pipeline.csv"
        require(
            r["begin"] == cursor and spec["name"] == name and sha(trace) == r["trace"], "package mismatch"
        )
        if r["pages"]:
            transfers += pages(name, trace, r, segment)
        if resident:
            consumers += resident_links(run / name, spec, rows, prior, len(phases), segment)
        else:
            consumers += links(run / name / "actual.ddr_handoff.tsv", spec, rows, prior)
        require(t["net"] == t["net_idle"] + t["mxm_ticks"] + t["vxm_ticks"] - t["simultaneous"], "occupancy")
        phases.append(
            dict(
                package=name,
                begin=cursor,
                invocation_start=cursor + t["input"],
                ready=r["output_ready"],
                end_including_store=cursor + t["end"],
                store_role="diagnostic" if name == "res2" else ("retained" if resident else "handoff"),
                **{
                    k: t[k]
                    for k in (
                        "input",
                        "host_input",
                        "ddr_load",
                        "invocation",
                        "pure_wait",
                        "net",
                        "mxm_slots",
                        "vxm_slots",
                        "mxm_ticks",
                        "vxm_ticks",
                        "simultaneous",
                        "net_idle",
                        "store",
                    )
                },
                **{window + "_" + k: v for window in ["total", "net"] for k, v in r[window].items()}
            )
        )
        cursor += t["end"]
    retained = sum(row["transfers"].get("retained_inputs", 0) for row in rows.values())
    require(
        len(transfers) == 169 and retained in (0, 17)
        and len(consumers) == (176 + retained if resident else 74)
        and sum(p["additional_wait"] for p in transfers) == data["pure_wait"]
        and cursor == data["total"]["cycles"] + data["diagnostic_readback"],
        "incomplete",
    )
    out.mkdir(exist_ok=True)
    for file, items in [("phases", phases), ("pages", transfers), ("links", consumers)]:
        write_index(out / (file + ".csv"), items)
        print(file, len(items))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "measured", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    export(a.run, a.measured, a.out)
