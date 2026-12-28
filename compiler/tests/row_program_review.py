"""Recompute the scores of physically compiled H3 schedules, including rejected floors."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

from row_program_compute import compute


def require(ok, message):
    if not ok:
        raise ValueError(message)


def review(manifest):
    doc = json.loads(manifest.read_bytes())
    word, units = doc["matrix_word"], doc["mxm_units"]
    require(word == 320 and units == 4 and doc["width"] == 5376, "expected MAX H3 FFN")
    variants = {v["rows"]: v for v in doc["variants"] if "error" not in v}
    root = manifest.parent / doc["root"]
    result = {}
    for n, v in variants.items():
        schedule = root / v["directory"] / "decoder_layer.schedule.mlir"
        hist, last, digest = compute(schedule, n)
        require(last <= v["static_cycles"], f"early end at M={n}")
        hist[0] += v["static_cycles"] - last
        slots = sum(k*cycles for k, cycles in hist.items())
        require(slots == v["mxm_slots"] == 2295*n, f"work mismatch at M={n}")
        result[n] = dict(schedule_sha256=digest, concurrency=dict(hist),
                         compute_union=v["static_cycles"]-hist[0],
                         static_cycles=v["static_cycles"], slots=slots)
    offers = []
    for c in doc["candidates"]:
        if c["status"] != "verified_static_only":
            continue
        a, b = c["main_rows"], c["tail_rows"]
        count = c["calls"] - 1
        require(count >= 0 and count*a+c["tail_live"] == doc["rows"]
                and 0 < c["tail_live"] <= b, "invalid coverage")
        def total(key):
            return count*variants[a][key] + variants[b][key]
        slots, cycles = total("mxm_slots"), total("static_cycles")
        price = cycles + total("estimated_startup") + total("estimated_wait")
        price += count*variants[a]["estimated_download"]
        require((cycles, price, slots) == (c["static_cycles"], c["estimated_cycles"], c["mxm_slots"]),
                f"candidate cost mismatch at M={a}")
        ratio = Fraction(slots, units*cycles)
        preserves = ratio >= Fraction(variants[word]["mxm_slots"], units*variants[word]["static_cycles"])
        require(c["preserves_baseline_net_mxm"] == preserves, f"invalid floor at M={a}")
        require(abs(c["static_net_mxm_pct"]-float(100*ratio)) < 1e-7, "incorrect MXM percentage")
        offers.append((price, a, b, preserves))
    for name in ("constrained", "unconstrained"):
        best = min(p for p, a, b, qualifies in offers if qualifies or name == "unconstrained")
        item = doc[name]
        eligible = [p for p, a, b, ok in offers if (ok or name == "unconstrained")
                    and (a, b) == (item["main_rows"], item["tail_rows"])]
        require(eligible == [best] and item["estimated_cycles"] == best, "incorrect " + name)
    key = {"preserve_baseline_net_mxm": "constrained",
           "min_estimated_cycles": "unconstrained"}[doc["selection_policy"]]
    for k in ("main_rows", "tail_rows", "static_cycles", "estimated_cycles"):
        require(doc[k] == doc[key][k], "incorrect selection")
    require([r["physical_rows"] for r in doc["requests"]] ==
            [doc["main_rows"]]*(doc[key]["calls"]-1)+[doc["tail_rows"]], "incorrect program")
    return dict(verified_offers=len(offers), selected=doc[key], variants=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    args = p.parse_args()
    print(json.dumps(review(args.manifest), indent=2))
