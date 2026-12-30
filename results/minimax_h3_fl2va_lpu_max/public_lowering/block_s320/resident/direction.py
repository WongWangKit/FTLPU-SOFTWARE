"""Check the two MAX RX-link policies with identical S320 compute images.

No model execution is emulated here. Match C2C issue PCs to their decoded
RX commands and their MEM sync partners. For occupancy, report receiver
*lease* time, which includes intervals while the channel has no payload.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from compare import aggregate, delta
from h3_block_evidence import (MAC, STAGES, command_rows, emit_intervals,
                               fields, load, records, require, sha)
from leases import link_costs, page_times


def verify_program(root, name, timing):
    part = root / "run1" / name
    icu = part / "task0" / "icu"
    table = {int(r["binding"]): r for r in records(root / f"{name}-nvx2.csv")}
    pages = page_times(root, name, table)
    uses = list(table)
    slots = {}
    expected = {}
    received = defaultdict(int)
    for side in ("E", "W"):
        stores = {}
        for path in sorted(icu.glob(f"mem_{side}_*.icu.csv")):
            _, _, loc, bank = path.name.split(".")[0].split("_")
            for m in command_rows(icu, path.name.split(".")[0], "execution_transport"):
                require(m["opcode"] == "MEM_WRITE_SYNC", "unexpected weight service")
                d = fields(m["details"])
                tag = int(d["synchronization_tag"])
                require(tag not in stores and int(d["address_stride"]) == 1 and
                        int(d["count"]) == int(m["expanded_fu_issues"]), "MEM synchronization")
                stores[tag] = (d["stream"], int(d["count"]), int(loc[5:]), int(bank[4:]))
        n = -1
        for cmd in command_rows(icu, "c2c_rx_" + side, "execution"):
            if cmd["opcode"] == "SYNC_LAUNCH":
                n += 1
                continue
            require(cmd["opcode"] == "RECEIVE" and 0 <= n < len(uses), "receiver page")
            f = fields(cmd["details"])
            i = uses[n]
            streams = pages[i]["streams"].split("/")
            lane = int(f["lane"])
            require(0 <= lane < len(streams), "receiver lane")
            sr = "W" + streams[lane]
            q = stores.pop(int(f["synchronization_tag"]))
            require(sr == f["fabric_stream"] == q[0] and int(f["vectors"]) == q[1]
                    and q[3] == pages[i]["bank"], f"{name}/{i}/{side} RX-MEM handshake")
            require((i, side, lane) not in slots, "duplicate receiver lane")
            slots[i, side, lane] = sr
            key = side, int(cmd["pc_word"])
            require(key not in expected, "aliased PC")
            expected[key] = (i, lane, q[2], q[3])
            received[i] += q[1]
        require(n + 1 == len(uses) and not stores, "unclaimed weight transfers")
    for i in uses:
        require(received[i]*320 == pages[i]["physical_bytes"], f"{name}/{i} transfer bytes")

    first, ready = timing["input"], timing["ready"]
    busy = np.zeros(ready, bool)
    rx = defaultdict(list)
    for e in records(part / "runtime.pipeline.csv"):
        resource = e["resource"]
        if resource == "VXM.Result":
            for a, b in emit_intervals(e):
                busy[a:b] = True
        elif resource in ("C2C.E.RX", "C2C.W.RX"):
            for a, b in emit_intervals(e):
                if b <= first or a >= ready:
                    continue
                f = fields(e["detail"])
                key = resource[4], int(f["pc"])
                require(key in expected and b == a+1 and f["source"] == "runtime", "RX acceptance")
                i, *config = expected.pop(key)
                require(config == [int(f[k]) for k in ("stream", "target_slice", "bank")],
                        f"{name}/{i} actual RX disagrees with linked ICU")
                rx[i].append(a)
    require(not expected and set(rx) == set(uses), "unexecuted RX command")
    # The trace for each package uses a local clock. Prefetch metadata
    # reports physical cycles from the originating session.
    for e in records(part / "runtime.pipeline.csv"):
        if e["resource"] != "C2C.E.Prefetch":
            continue
        f = fields(e["detail"])
        i = int(f["bindings"])
        release = min(ready, min(rx[i]) + int(f["transport_ready"]) - int(f["first_rx_cycle"]))
        require(min(rx[i]) >= first and max(rx[i]) < release, f"{name}/{i} RX window")
        pages[i]["rx_accepts"] = len(rx[i])
        pages[i]["lease_with_result"] = int(busy[min(rx[i]):release].sum())
    return pages


def compare(before, after):
    summary = {}
    waves = {}
    base = load(before / "summary.json")
    for tag, path in (("before", before), ("after", after)):
        s = load(path / "summary.json")
        require(sha(path / "launch.json") == sha(before / "launch.json") == s["execution"]["manifest"],
                "different input or nominal program")
        require(all(s[key] == base[key] for key in (
            "checkpoint", "synthetic_hidden", "target", "logical_mac", "mxm_slots", "vxm_slots",
            "transport", "host_operations", "native_bit_differences", "source_thresholds",
            "end_to_end_threshold_pass", "net", "frames", "simultaneous", "net_idle")),
            "different arithmetic or compute calendar")
        require(s["execution"]["exporter"] == base["execution"]["exporter"], "ICU exporter changed")
        require(load(path / "mem.json")["measured"] == s["pipeline_sha256"], "MEM trace mismatch")
        for job in ("run1", "diag1"):
            policy = fields((path / (job + ".policy")).read_text())
            require(policy["FTLPU_PIN_MXM_RESULT_STREAMS"] == "0" and
                    policy["diagnose"] == str(int(job == "diag1")), f"{tag} policy")
        for name in STAGES:
            x, y = s["packages"][name], base["packages"][name]
            require(x["result"] == y["result"] and x["nominal_task"] == y["nominal_task"]
                    and x["icu"]["native_images"] == y["icu"]["native_images"] and
                    x["timing"]["net"] == y["timing"]["net"], "different computation")
        summary[tag] = aggregate(path, tag, s, path / "run1")
        waves[tag] = {n: verify_program(path, n, s["packages"][n]["timing"]) for n in MAC}

    details = []
    effects = {}
    for name in MAC:
        a, b = waves["before"][name], waves["after"][name]
        require(list(a) == list(b), "different page order")
        for i in a:
            require(all(a[i][k] == b[i][k] for k in
                        ("bank", "logical_stop", "ready", "physical_bytes", "rx_accepts")),
                    f"{name}/{i} different page")
            require(b[i]["lease"] <= a[i]["lease"], f"{name}/{i} later lease")
            row = dict(package=name, binding=i, stop=a[i]["logical_stop"])
            for k in ("streams", "lease", "latency", "rx_accepts", "lease_with_result",
                      "transfer_cycles", "additional_wait", "transfer_and_either"):
                row[f"old_{k}"] = a[i][k]
                row[f"new_{k}"] = b[i][k]
            details.append(row)
        def diff(k):
            return sum(a[i][k] - b[i][k] for i in a)
        effects[name] = dict(pages=len(a), earlier=sum(a[i]["lease"] > b[i]["lease"] for i in a),
                             different_streams=sum(a[i]["streams"] != b[i]["streams"] for i in a),
                             earlier_sum=diff("lease"), dma_to_rx_saved=diff("latency"),
                             wait_saved=diff("additional_wait"),
                             rx_commands=sum(r["rx_accepts"] for r in b.values()))
    savings = delta(summary["before"], summary["after"])
    savings["upload_by_stage"] = link_costs(
        summary["before"], summary["after"], savings, {k: v["wait_saved"] for k, v in effects.items()})
    return dict(variants=summary, pages=effects, savings=savings), details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("before", "after", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    opt = parser.parse_args()
    report, data = compare(opt.before, opt.after)
    with opt.out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    opt.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report["pages"], report["savings"])
