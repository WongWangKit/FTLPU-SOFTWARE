"""Account for MXM capacity and execution time on a complete block.

Use h3_block_evidence.py first in every run directory. One row of the
capacity table represents one MXM slot for one net cycle. SXM/command
activity only classifies intervals when both arithmetic engines are idle.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from columns import clock
from h3_block_evidence import MAC, MXM, VXM, STAGES, load, records, require, sha, window


def partition(folder, row):
    require(sha(folder / "runtime.pipeline.csv") == row["trace"], "trace was replaced")
    t, signals = window(folder)
    require(t == row["timing"], "timing was replaced")
    m = np.stack([signals[k] for k in MXM]).sum(axis=0)
    v = np.stack([signals[k] for k in VXM]).sum(axis=0)
    sxm = signals["SXM.W.Transpose"] | signals["SXM.E.Transpose"]
    busy = signals["VXM.CommandBusy"]
    dual = (m == 0) & (v == 0)
    columns = {
        "mxm_busy": int(m.sum()),
        "mxm_1_to_3_unused": int((4 - m[m > 0]).sum()),
        "vxm_alone": 4 * int(((m == 0) & (v > 0)).sum()),
        "idle_sxm_and_command": 4 * int((dual & sxm & busy).sum()),
        "idle_sxm_alone": 4 * int((dual & sxm & ~busy).sum()),
        "idle_command_alone": 4 * int((dual & ~sxm & busy).sum()),
        "idle_other": 4 * int((dual & ~sxm & ~busy).sum()),
    }
    require(sum(columns.values()) == 4 * t["net"] and columns["mxm_busy"] == t["mxm_slots"]
            and sum(v for k, v in columns.items() if k.startswith("idle_")) == 4 * t["net_idle"],
            "inconsistent capacity accounting")
    return dict(mxm_lanes=columns,
                ticks_by_active_mxm=[int((m == count).sum()) for count in range(5)],
                net=t["net"], simultaneous=t["simultaneous"], net_idle=t["net_idle"],
                vxm_active=t["vxm_ticks"], transfer=t["input"], pure_wait=t["pure_wait"],
                store=t["store"], trace=row["trace"])


def aggregate(root, tag, measured, session):
    check = load(root / "check.json")
    require(all(check["residuals"][name]["bf16"]["all"]["outside"] ==
                measured["packages"][name]["result"]["reference"]["native_vs_bf16"]["outside"]
                for name in ("res1", "res2")),
            "official accuracy changed, review the new reference")
    require(measured["native_bit_differences"] == measured["host_operations"] == 0, "coverage failed")
    summary = {key: measured[key] for key in (
        "total", "net", "mxm_slots", "vxm_slots", "frames", "logical_mac", "first_input",
        "all_host_input", "all_ddr_load", "handoff_store", "pure_wait", "diagnostic_readback",
        "net_idle", "simultaneous", "execution", "pipeline_sha256", "icu_index_sha256",
    )}
    rows = measured["packages"]
    summary["summary_sha256"] = sha(root / "summary.json")
    summary["wall"] = clock(session)
    summary["intermediate"] = measured.get("transport", "ddr")
    if "diagnostic_execution" in measured:
        summary["diagnostic_wall"] = clock(root / "diag1")
    summary["net_breakdown"] = {}
    total = Counter()
    for name in STAGES:
        detail = partition(session / name, rows[name])
        total.update(detail["mxm_lanes"])
        detail.update(frames=rows[name]["icu"]["vxm_frames"],
                      aliases=rows[name].get("aliases", 0),
                      native=rows[name]["result"]["sha256"],
                      task=rows[name]["nominal_task"])
        summary["net_breakdown"][name] = detail
    require(sum(total.values()) == 4 * measured["net"]["cycles"], "incorrect full-layer denominator")
    summary["net_mxm_lanes"] = dict(total)
    page_count = 0
    summary["external"] = {}
    for name in MAC:
        pages = [e for e in records(root / "pages.csv") if e["package"] == name]
        page_count += len(pages)
        wait = sum(int(e["additional_wait"]) for e in pages)
        require(wait == rows[name]["timing"]["pure_wait"], "page wait total")
        summary["external"][name] = dict(
            pages=len(pages), pages_with_wait=sum(int(e["additional_wait"]) > 0 for e in pages),
            physical_bytes=sum(int(e["physical_bytes"]) for e in pages), pure_wait=wait,
            elapsed=sum(int(e["transfer_cycles"]) for e in pages),
            overlap=sum(int(e["transfer_and_either"]) for e in pages))
    require(page_count == 169 and sum(x["pure_wait"] for x in summary["external"].values())
            == measured["pure_wait"], "missing dynamic page operations")
    projection_ticks = sum(rows[name]["timing"]["net"] for name in MAC)
    require(sum(rows[name]["timing"]["mxm_slots"] for name in MAC) == measured["mxm_slots"],
            "missing projection")
    summary["physical_projection_segments"] = dict(
        net=projection_ticks, weighted_mxm=measured["mxm_slots"] / (4 * projection_ticks),
        other_net=measured["net"]["cycles"] - projection_ticks)
    require(measured["total"]["cycles"] == measured["net"]["cycles"]
            + sum(measured[k] for k in ("pure_wait", "all_host_input", "all_ddr_load", "handoff_store")),
            f"{tag} accounting")
    return summary


def delta(x, y):
    # Positive entries denote fewer cycles with the candidate.
    parts = {k: x[k] - y[k] for k in ("all_host_input", "all_ddr_load", "handoff_store", "pure_wait")}
    parts["net"] = x["net"]["cycles"] - y["net"]["cycles"]
    parts["total"] = x["total"]["cycles"] - y["total"]["cycles"]
    require(parts["total"] == sum(parts.values()) - parts["total"], "cycle delta")
    parts["readback"] = x["diagnostic_readback"] - y["diagnostic_readback"]
    parts["net_by_stage"] = {
        k: x["net_breakdown"][k]["net"] - y["net_breakdown"][k]["net"] for k in STAGES
    }
    require(sum(parts["net_by_stage"].values()) == parts["net"], "net stage deltas")
    return parts

def compare(folders, server):
    evidence = {key: load(path / "summary.json") for key, path in folders.items()}
    primary, base = evidence["packed"], evidence["ddr"]
    require(primary["execution"]["runner"] == base["execution"]["runner"]
            and primary["execution"]["exporter"] == base["execution"]["exporter"],
            "main A/B must use identical runner and ICU exporter")
    require(primary.get("transport") == "sram" and "transport" not in base,
            "missing transport control")
    report = dict(server=server, checkpoint=primary["checkpoint"], target=primary["target"],
                  synthetic_hidden=primary["synthetic_hidden"], variants={}, savings={})
    for key, e in evidence.items():
        require(all(e[k] == primary[k] for k in (
            "checkpoint", "synthetic_hidden", "target", "logical_mac", "mxm_slots",
            "host_operations", "native_bit_differences", "source_thresholds", "end_to_end_threshold_pass")),
            f"{key} input, target, arithmetic or threshold mismatch")
        for name in STAGES:
            x, y = e["packages"][name], primary["packages"][name]
            require(x["pages"] == y["pages"]
                    and {k: v for k, v in x["result"].items() if k != "readback"}
                    == {k: v for k, v in y["result"].items() if k != "readback"},
                    f"{key} has different outputs in {name}")
            if name in MAC:
                require(x["nominal_task"] == y["nominal_task"]
                        and x["icu"]["native_images"] == y["icu"]["native_images"],
                        f"{key} has different arithmetic images in {name}")
        root = folders[key]
        v = aggregate(root, key, e, root / "run1")
        report["variants"][key] = v
        print(key, v["total"]["cycles"], v["net"]["cycles"], v["net_idle"], v["frames"])
    for pair in (("ddr", "packed"), ("ddr", "sram"), ("sram", "paired"), ("paired", "packed")):
        if all(k in evidence for k in pair):
            report["savings"]["_to_".join(pair)] = delta(*(report["variants"][k] for k in pair))
    p = report["variants"]["packed"]
    base_pair = p["physical_projection_segments"]
    # A bound for the observed, serial six-package decomposition only. Keep
    # both projection schedules unchanged. Even with ideal issue and no
    # latency, each non-MXM package needs enough slots for its actual work.
    vector_floor = {k: (q["timing"]["vxm_slots"] + 15) // 16
                    for k, q in primary["packages"].items() if k not in MAC}
    cycles = base_pair["net"] + sum(vector_floor.values())
    report["bound_for_these_six_serial_programs"] = dict(
        vector_slot_floor=vector_floor, min_net_cycles=cycles,
        max_net_mxm=primary["mxm_slots"] / (4 * cycles))
    limit = (10 * primary["mxm_slots"]) // 36
    report["net_90_at_fixed_mxm_work"] = dict(max_cycles=limit,
                                              room_after_matrix_segments=limit - base_pair["net"],
                                              min_cycles_outside_serial_path=max(0, cycles - limit),
                                              reduction_needed=max(0, p["net"]["cycles"] - limit))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("ddr", "packed", "sram", "paired"):
        p.add_argument("--" + label, type=Path, required=label in ("ddr", "packed"))
    p.add_argument("--server", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = compare({k: getattr(a, k) for k in ("ddr", "sram", "paired", "packed") if getattr(a, k)}, a.server)
    a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result["savings"]["ddr_to_packed"])
