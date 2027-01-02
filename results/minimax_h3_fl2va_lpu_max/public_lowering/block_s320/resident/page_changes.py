"""Reconcile the observed page waits across same-toolchain runtime experiments."""
from pathlib import Path
import csv
import json
import sys


def load(path):
    return json.loads(path.read_bytes())


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def measured(folder):
    summary = load(folder / "summary.json")
    rows = {}
    with (folder / "receivers.csv").open(encoding="utf-8-sig") as table:
        for raw in csv.DictReader(table):
            stage = raw.pop("name")
            r = {k: int(v) for k, v in raw.items()}
            key = stage, r["binding"]
            require(key not in rows, f"reused page {key}")
            budget = r["stop"] - r["receive_lease"]
            service = r["transport_ready"] - r["first_rx"]
            require(service == r["after_rx"] and budget == r["deadline"] - r["first_rx"]
                    and min(budget, service) >= 0, f"inconsistent receive window {key}")
            require(r["wait"] == max(0, service - budget), f"wrong exposed latency {key}")
            rows[key] = dict(r, budget=budget)
    require(len(rows) == 169 and sum(x["wait"] for x in rows.values()) == summary["pure_wait"],
            f"incorrect stall total for {folder}")
    require(summary["host_operations"] == summary["native_bit_differences"] == 0, "unexpected computation")
    return summary, rows


def compare(previous, current):
    prev, left = previous
    now, right = current
    require(prev["execution"]["runner"] == now["execution"]["runner"], "different runner")
    for k in ("target", "synthetic_hidden", "checkpoint", "mxm_slots", "logical_mac"):
        require(prev[k] == now[k], f"mismatched {k}")
    require(list(left) == list(right), "different page order")
    for (stage, binding), a in left.items():
        b = right[stage, binding]
        require(a["bank"] == b["bank"] and a["physical_bytes"] == b["physical_bytes"], "different page")
        yield dict(stage=stage, binding=binding, bank=b["bank"], physical_bytes=b["physical_bytes"],
                   prior_budget=a["budget"], budget=b["budget"], prior_service=a["after_rx"],
                   service=b["after_rx"], prior_wait=a["wait"], wait=b["wait"], delta=b["wait"]-a["wait"],
                   logical_stop_shift=b["stop"]-a["stop"], logical_lease_shift=b["receive_lease"]-a["receive_lease"],
                   actual_rx_shift=b["first_rx"]-a["first_rx"])


if __name__ == "__main__":
    work, out, *cases = sys.argv[1:]
    require(len(cases) >= 2 and all(x.isdigit() for x in cases), "provide consecutive archive numbers")
    prev = measured(Path(work) / ("obs" + cases[0]))
    with Path(out).open("w", encoding="utf8", newline="") as f:
        writer = None
        for before, after in zip(cases, cases[1:]):
            now = measured(Path(work) / ("obs" + after))
            rows = list(compare(prev, now))
            for stage in ("attention", "ffn"):
                changes = [r["delta"] for r in rows if r["stage"] == stage]
                print(before, after, stage, sum(x != 0 for x in changes), sum(changes))
            for r in rows:
                line = dict(previous=before, current=after, **r)
                if writer is None:
                    writer = csv.DictWriter(f, list(line), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(line)
            prev = now
