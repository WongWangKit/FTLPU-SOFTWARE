"""Check a route-only placement against independently decoded prefetch windows.

Both inputs are static device directories with graph_plan.json, ICU CSVs and
leases.log produced by nvx2_overlap_test on the corresponding task image.
"""
import argparse
import csv
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

from h3_qk_static_trace import rows
from h3_receive_routes import operand_rows


def require(ok, message):
    if not ok:
        raise ValueError(message)


def leases(root):
    lines = (root/"leases.log").read_text(encoding="utf-8-sig").splitlines()
    records = list(csv.DictReader(line for line in lines if line and not line.startswith("Static")))
    require(records and f"Static leases verified for {len(records)} uses across {len(records)} transfers"
            in lines, "missing independently verified transfers")
    out = {}
    for row in records:
        key = int(row["binding"]), int(row["stop"])
        require(key not in out, "ambiguous page")
        ports = [int(x) for x in row["streams"].split("|")]
        require(int(row["lanes"]) == len(ports) == len(set(ports)) and
                all(0 <= x < 32 for x in ports), "invalid receive lanes")
        require(max(int(row[k]) for k in ("previous_release", "mem_floor", "epoch_floor"))
                <= int(row["launch"]) <= key[1], "receive before release")
        out[key] = row
    return out


def compare(baseline, device):
    before, after = leases(baseline), leases(device)
    require(before.keys() == after.keys(), "changed stop association")
    graph = json.loads((device/"graph_plan.json").read_bytes())
    regions = graph["physical_schedule"]["regions"]
    changes = [r for r in regions if r.get("role") == "page_receiver_route"]
    require(changes, "no changed routes")
    by_page = defaultdict(list)
    for r in changes:
        by_page[r["binding"], r["end"]].append(r)
    require(by_page.keys() <= after.keys(), "unknown binding")
    gain = 0
    for k, a in before.items():
        b = after[k]
        if k not in by_page:
            require(a == b, f"unrelated lease changed {k}")
            continue
        for field in a:
            if field not in ("launch", "streams", "available"):
                require(a[field] == b[field], f"changed {field} on {k}")
        edge = int(a["launch"])
        for r in by_page[k]:
            require(r["start"] == int(a["epoch_floor"]) and edge == r["start"] + r["old_rx"]
                    and r["new_rx"] < r["old_rx"], f"unproved decision {k}")
            edge = r["start"] + r["new_rx"]
        require(edge == int(b["launch"]) and int(b["available"]) == k[1]-edge, f"incorrect edge {k}")
        gain += int(a["launch"])-edge

    # The logical programs must still agree exactly. The ordinary strict
    # column test independently checks the physical instruction image.
    icu = device/"icu"
    require({p.name for p in icu.glob("mem_*.icu.csv")} ==
            {p.name for p in (baseline/"icu").glob("mem_*.icu.csv")}, "missing MEM queue")
    logical = operand_rows(icu, graph, rows)
    for f in [icu/"vxm_columns.csv", icu/"vxm_program.csv", *icu.glob("mem_*.icu.csv")]:
        for a, b in zip(rows(baseline/"icu"/f.name), logical(f), strict=True):
            require(a == {k: v for k, v in b.items() if isinstance(k, str)},
                    f"non-routing change in {f.name}")
    for field, value in (("width", 3), ("to", changes[0]["from"]), ("to", 32),
                         ("new_rx", changes[0]["old_rx"]), ("frame", -1)):
        wrong = deepcopy(changes)
        wrong[0][field] = value
        try:
            operand_rows(icu, {"physical_schedule": {"regions": wrong}}, rows)
        except ValueError:
            continue
        raise AssertionError(f"accepted corrupt {field}")
    print(f"{len(changes)} frames, {len(by_page)} earlier of {len(after)} pages, "
          f"{gain} additional RX cycles, five corrupt records rejected")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("device", type=Path)
    args = cli.parse_args()
    compare(args.baseline, args.device)
