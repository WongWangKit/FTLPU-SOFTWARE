"""Separate delayed C2C receive permission from transfer and exposed stalls."""

import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "compiler/tests"))
from h3_block_evidence import fields, records
from h3_block_link import require, sha


def index(rows, side):
    by_id = {}
    for row in rows:
        if row["resource"] != "C2C." + side + ".Prefetch":
            continue
        f = fields(row["detail"])
        key = int(f["bindings"])
        require(key not in by_id, f"reused binding {key}")
        by_id[key] = {k: int(f[k]) for k in (
            "bank", "bytes", "stop_cycle", "lease_cycle", "first_dma_cycle",
            "first_dma_logical", "first_rx_cycle", "transport_ready",
        )}
    return by_id


def stage(directory, name):
    trace = directory / "run1" / name / "runtime.pipeline.csv"
    halves = [index(records(trace), side) for side in "EW"]
    require(halves[0] == halves[1], "unequal hemisphere lease or size")
    leases = {int(r["binding"]): {k: int(r[k]) for k in (
        "bank", "launch", "stop", "previous_release", "mem_floor", "epoch_floor",
    )} for r in records(directory / (name + "-nvx2.csv"))}
    pages = [r for r in records(directory / "pages.csv") if r["package"] == name]
    require(set(leases) == set(halves[0]) and len(pages) == len(leases), "incomplete page trace")
    items = []
    for page in pages:
        key = int(page["binding"])
        plan, measured = leases[key], halves[0].pop(key)
        start = measured["first_dma_cycle"]
        first = measured["first_rx_cycle"]
        ready = measured["transport_ready"]
        require(plan["bank"] == measured["bank"] == int(page["bank"]) and
                plan["launch"] == measured["lease_cycle"] and
                plan["stop"] == measured["stop_cycle"] == int(page["logical_stop"]) and
                2 * measured["bytes"] == int(page["physical_bytes"]), "linked lease or payload mismatch")
        # Prefetch bars begin at the tick after DMA was first issued.
        require(start + 1 == int(page["dma_begin"]) and ready == int(page["transport_ready"]) and
                start <= first <= ready, "mismatched physical interval")
        expected = max(0, plan["launch"] - measured["first_dma_logical"])
        require(first - start == expected, "receiver start does not match logical eligibility")
        available = int(page["remaining_needed_at"])
        stalled = max(0, ready - available)
        require(stalled == int(page["additional_wait"]), "wait not accounted for")
        items.append(dict(
            name=name, binding=key, bank=plan["bank"], physical_bytes=int(page["physical_bytes"]),
            first_dma=start, first_rx=first, transport_ready=ready, deadline=available,
            before_rx=first - start, after_rx=ready - first, wait=stalled,
            memory_floor=plan["mem_floor"], epoch_floor=plan["epoch_floor"],
            receive_lease=plan["launch"], previous_release=plan["previous_release"],
            first_dma_logical=measured["first_dma_logical"], stop=plan["stop"],
        ))
    require(not halves[0], "unmatched transfer")
    phase, = (r for r in records(directory / "phases.csv") if r["package"] == name)
    report = {k: sum(r[k] for r in items) for k in ("physical_bytes", "before_rx", "after_rx", "wait")}
    require(report["wait"] == int(phase["pure_wait"]), "stage wait total")
    report.update(pages=len(items), source=sha(trace),
                  last_ready=items[-1]["transport_ready"], first_dma=items[0]["first_dma"])
    return report, items


def audit(directory, prefix):
    summary, all_rows = {}, []
    for name in ("attention", "ffn"):
        summary[name], rows = stage(directory, name)
        all_rows.extend(rows)
        print(name, len(rows), *(summary[name][k] for k in ("before_rx", "after_rx", "wait")))
    require(len(all_rows) == 169, "wrong layer")
    with prefix.with_suffix(".csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n",
                                           encoding="utf8", newline="\n")


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
