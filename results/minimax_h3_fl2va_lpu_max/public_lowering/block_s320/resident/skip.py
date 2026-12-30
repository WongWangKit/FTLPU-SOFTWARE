"""Attribute input retention and column scheduling to complete S320 runs."""
import argparse
import json
from pathlib import Path

from compare import aggregate, delta
from h3_block_evidence import MAC, STAGES, fields, load, records, require, sha
from leases import link_costs, page_times


def physical_inputs(launch):
    # Count the original imported input and its previous duplicate once each.
    entries = {k: v for k, v in launch["sources"].items() if k.endswith(".bin")}
    for item in launch["parts"][2].get("input_reuse", []):
        src, dst = item["source"], item["view"]
        require(item["mask"] == 2 and item["package"] == 0 and src["logical_argument"] == 0
                and dict(dst, binding_index=src["binding_index"]) == src, "skip origin")
        key = f'res1/input{dst["binding_index"]}.bin'
        require(key not in entries, "still uploads the skip")
        entries[key] = entries[f'msa/input{src["binding_index"]}.bin']
    return entries


def audit(roots):
    base = load(roots["control"] / "summary.json")
    old = load(roots["control"] / "launch.json")
    reports, changes, all_pages, addresses = {}, {}, {}, {}
    for name, root in roots.items():
        measured, launch = load(root / "summary.json"), load(root / "launch.json")
        require(all(measured[k] == base[k] for k in
                    ("checkpoint", "synthetic_hidden", "target", "logical_mac", "mxm_slots",
                     "host_operations", "native_bit_differences", "source_thresholds",
                     "transport", "end_to_end_threshold_pass")), "changed shape, precision or accuracy")
        require(sha(root / "launch.json") == measured["execution"]["manifest"], "wrong manifest")
        require(all(measured["execution"][k] == base["execution"][k] for k in ("runner", "exporter")),
                "different runtime")
        require(physical_inputs(launch) == physical_inputs(old), "different physical input bytes")
        for path in ("run1", "diag1"):
            a = fields((root / (path + ".policy")).read_text())
            require(a["FTLPU_PIN_MXM_RESULT_STREAMS"] == "0" and a["diagnose"] == str(int(path == "diag1")),
                    "wrong launch mode")
        require([p["name"] for p in launch["parts"]] == STAGES, "stages")
        for p, prior in zip(launch["parts"], old["parts"], strict=True):
            stage = p["name"]
            x, y = measured["packages"][stage], base["packages"][stage]
            require(x["result"] == y["result"] and p["plan"] == prior["plan"], "result or Plan changed")
            if stage in MAC:
                require(x["nominal_task"] == y["nominal_task"] and p["package"] == prior["package"] and
                        x["icu"]["native_images"] == y["icu"]["native_images"], "projection changed")
        mem = load(root / "mem.json")
        require(mem["measured"] == measured["pipeline_sha256"], "wrong memory trace")
        retained = name != "control"
        inputs = launch["parts"][2].get("input_reuse", [])
        require(len(inputs) == (17 if retained else 0) and
                sum(p["external_files"] for p in launch["parts"]) == (390 if retained else 407),
                "upload count")
        require([mem["packages"][s].get("retained_input_rows", 0) for s in STAGES] ==
                ([10880] * 3 if retained else [0] * 3) + [0] * 3, "unproven storage lifetime")
        links = [r for r in records(root / "links.csv") if r["producer"] == "msa.input"]
        require(len(links) == len(inputs) and all(
            row["consumer"] == "res1" and int(row["side_mask"]) == 2 and
            int(row["rows"]) == 320 and int(row["stride"]) == 1 for row in links),
            "unverified retained input")
        addresses[name] = [
            {k: int(row[k]) for k in ("first_column", "channels", "bank", "base_row", "side_mask")} |
            {"slices": list(map(int, row["slices"].split()))} for row in links]
        reports[name] = aggregate(root, name, measured, root / "run1")
        all_pages[name] = {}
        for s in MAC:
            table = {int(r["binding"]): r for r in records(root / f"{s}-nvx2.csv")}
            all_pages[name][s] = page_times(root, s, table)

    previous = "control"
    for tag in list(roots)[1:]:
        for start in dict.fromkeys(("control", previous)):
            a, b = reports[start], reports[tag]
            diff = delta(a, b)
            waits = {}
            for s in MAC:
                x, y = all_pages[start][s], all_pages[tag][s]
                require(x.keys() == y.keys() and all(
                    x[i][k] == y[i][k] for i in x for k in
                    ("lease", "logical_stop", "bank", "streams", "physical_bytes", "ready")),
                    "inconsistent projection page schedule")
                waits[s] = sum(x[i]["additional_wait"] - y[i]["additional_wait"] for i in x)
            diff["upload_by_stage"] = link_costs(a, b, diff, waits)
            diff["wait_by_stage"] = waits
            changes[start + "_to_" + tag] = diff
        previous = tag
    return dict(variants=reports, input_locations=addresses, savings=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "retained", "spread", "out"):
        parser.add_argument("--" + key, type=Path, required=key != "spread")
    args = parser.parse_args()
    result = audit({k: v for k, v in vars(args).items() if k != "out" and v})
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["savings"])
