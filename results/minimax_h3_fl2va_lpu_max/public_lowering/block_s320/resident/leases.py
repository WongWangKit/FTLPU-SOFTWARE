"""Check the two timed S320 runs against their compiler, runtime and ICU traces.

The calendar predicts earliest logical receiver availability. Use actual
DMA/RX, consumer and wait events for service times, never summed advances.
Run h3_block_evidence.py and timeline.py first on each observation root.
"""
import argparse
import csv
import json
from pathlib import Path

from compare import aggregate, delta
from h3_block_evidence import MAC, STAGES, fields, load, records, require, sha


def page_times(folder, name, predicted=None):
    rows = {int(r["binding"]): r for r in records(folder / "pages.csv") if r["package"] == name}
    waves = {"E": {}, "W": {}}
    for row in records(folder / "run1" / name / "runtime.pipeline.csv"):
        if row["resource"] not in ("C2C.E.Prefetch", "C2C.W.Prefetch"):
            continue
        side = row["resource"][4]
        f = fields(row["detail"])
        i = int(f["bindings"])
        require(i in rows and i not in waves[side], f"{name}/{i} duplicate or unknown page")
        wave = waves[side][i] = {k: int(f[k]) for k in (
            "lease_cycle", "stop_cycle", "first_rx_cycle", "first_dma_cycle",
            "consumer_cycle", "bank", "bytes", "first_dma_logical")}
        wave["streams"] = tuple(map(int, f["fabric_streams"].split("/")))
        require(len(set(wave["streams"])) == len(wave["streams"]), "aliased C2C stream")
        require(max(wave["first_dma_logical"], wave["lease_cycle"]) <= wave["stop_cycle"]
                and wave["first_rx_cycle"] >= wave["first_dma_cycle"], f"{name}/{i} early receive")
        require(wave["stop_cycle"] == int(rows[i]["logical_stop"])
                and wave["bank"] == int(rows[i]["bank"]), f"{name}/{i} physical binding")
    require(waves["E"].keys() == waves["W"].keys() == rows.keys(), "incomplete transport trace")
    if predicted is not None:
        require(rows.keys() == predicted.keys(), f"{name} inspected page count")
    for i, row in rows.items():
        east, west = (waves[s][i] for s in ("E", "W"))
        for k in ("lease_cycle", "stop_cycle", "consumer_cycle", "bank", "streams"):
            require(east[k] == west[k], f"{name}/{i} mismatched {k} across hemispheres")
        require(east["bytes"] + west["bytes"] == int(row["physical_bytes"]), "page payload")
        if predicted is not None:
            e = predicted[i]
            require((int(e["launch"]), int(e["stop"]), int(e["bank"]), int(e["ready"])) ==
                    (east["lease_cycle"], east["stop_cycle"], east["bank"], east["consumer_cycle"]),
                    f"{name}/{i} C++ inspection disagrees with actual CModel")
            ports = tuple(map(int, e["streams"].split("|")))
            require(ports[:len(east["streams"])] == east["streams"],
                    f"{name}/{i} receiver stream order")
        row.update(lease=east["lease_cycle"], ready=east["consumer_cycle"],
                   streams="/".join(map(str, east["streams"])),
                   latency=min(x["first_rx_cycle"] for x in (east, west))
                           - min(x["first_dma_cycle"] for x in (east, west)))
        for k, v in row.items():
            if k not in ("package", "streams"):
                row[k] = int(v)
    return rows


def link_costs(before, after, savings, waiting):
    """Close the cycle balance on the actual clock, including all uploads.

    A continuous DDR model is shared across the six invocations. Delaying
    one request can change the service time of later, unchanged transfers.
    """
    per_stage = {k: before["net_breakdown"][k]["transfer"] - after["net_breakdown"][k]["transfer"]
                 for k in STAGES}
    require(before["intermediate"] == after["intermediate"] == "sram"
            and before["all_ddr_load"] == after["all_ddr_load"] == 0
            and before["handoff_store"] == after["handoff_store"] == 0, "intermediate DDR copy")
    require(all(before["net_breakdown"][name]["pure_wait"] - after["net_breakdown"][name]["pure_wait"]
                == waiting.get(name, 0) for name in STAGES), "unmatched wait in stage")
    require(savings["pure_wait"] == sum(waiting.values()) and
            savings["all_host_input"] == sum(per_stage.values()) and
            savings["total"] == sum(per_stage.values()) + sum(waiting.values()) + savings["net"],
            "unaccounted difference")
    return per_stage


def audit(folders):
    measured = {k: load(f / "summary.json") for k, f in folders.items()}
    baseline = measured["pinned"]
    summary = {}
    for tag, folder in folders.items():
        e = measured[tag]
        require(sha(folder / "launch.json") == sha(folders["pinned"] / "launch.json"),
                f"{tag} nominal packages or inputs differ")
        require(all(e[k] == baseline[k] for k in (
            "checkpoint", "synthetic_hidden", "target", "logical_mac", "mxm_slots", "vxm_slots",
            "transport", "host_operations", "native_bit_differences", "source_thresholds",
            "end_to_end_threshold_pass", "net", "frames", "simultaneous", "net_idle")),
            f"{tag} input, target, arithmetic, net timing or thresholds differ")
        if tag != "original":
            require(all(e["execution"][key] == baseline["execution"][key] for key in ("runner", "exporter")),
                    f"{tag} binaries differ")
            for job in ("run1", "diag1"):
                policy = fields((folder / f"{job}.policy").read_text())
                require(policy.get("FTLPU_PIN_MXM_RESULT_STREAMS") == str(int(tag == "pinned"))
                        and policy.get("diagnose") == str(int(job == "diag1")), f"{tag} {job} launch mode")
        for name in STAGES:
            x, y = e["packages"][name], baseline["packages"][name]
            require(x["result"] == y["result"] and x["nominal_task"] == y["nominal_task"]
                    and x["icu"]["native_images"] == y["icu"]["native_images"]
                    and x["timing"]["net"] == y["timing"]["net"], f"{tag}/{name} different computation")
        summary[tag] = aggregate(folder, tag, e, folder / "run1")
    if "original" in summary:
        require(not any(v for k, v in delta(summary["original"], summary["pinned"]).items()
                        if k != "net_by_stage"), "pinned run differs from original")
    evidence = []
    parts = {}
    for name in MAC:
        table = {int(r["binding"]): r for r in records(folders["timed"] / f"{name}-nvx2.csv")}
        runs = {k: page_times(f, name, table if k == "timed" else None) for k, f in folders.items()}
        a, b = runs["pinned"], runs["timed"]
        require(a.keys() == b.keys(), "missing binding")
        if "original" in runs:
            require(a == runs["original"], f"{name} pinned transport differs from original")
        for i, st in a.items():
            new = b[i]
            require(all(st[k] == new[k] for k in ("ready", "logical_stop", "bank", "physical_bytes")),
                    f"{name}/{i} different nominal placement")
            require(new["lease"] <= st["lease"], f"{name}/{i} later lease")
            detail = dict(package=name, binding=i, stop=st["logical_stop"],
                          pinned_streams=st["streams"], timed_streams=new["streams"])
            for key in ("lease", "latency", "transfer_cycles", "additional_wait", "transfer_and_either"):
                detail.update({f"pinned_{key}": st[key], f"timed_{key}": new[key]})
            evidence.append(detail)
        parts[name] = dict(pages=len(a), earlier=sum(a[i]["lease"] > b[i]["lease"] for i in a),
                           changed_streams=sum(a[i]["streams"] != b[i]["streams"] for i in a),
                           lease_advance_sum=sum(a[i]["lease"] - b[i]["lease"] for i in a),
                           pinned_dma_to_rx=sum(x["latency"] for x in a.values()),
                           timed_dma_to_rx=sum(x["latency"] for x in b.values()),
                           actual_saved=sum(a[i]["additional_wait"] - b[i]["additional_wait"] for i in a))
    changes = delta(summary["pinned"], summary["timed"])
    changes["upload_by_stage"] = link_costs(
        summary["pinned"], summary["timed"], changes, {k: v["actual_saved"] for k, v in parts.items()})
    return dict(variants=summary, savings=changes, by_projection=parts), evidence


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("pinned", "timed", "original"):
        ap.add_argument("--" + name, type=Path, required=(name != "original"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report, rows = audit({n: getattr(args, n) for n in ("pinned", "timed", "original") if getattr(args, n)})
    with args.out.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report["by_projection"], report["savings"])
