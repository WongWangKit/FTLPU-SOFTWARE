"""Recheck measured BF16 residuals against the pinned CPU forwards.

Works from the recorded outputs and reference directory, independently
of the compiler and model import. All totals use simulated device cycles.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

STAGES = ("msa", "attention", "res1", "mlp", "ffn", "res2")
LABELS = ("unfused", "fused", "frontend", "batched")
N, C = 320, 5376


def load(p):
    return json.loads(p.read_bytes())


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bf16(p, expected):
    require(digest(p) == expected and p.stat().st_size == N * C * 2, str(p))
    bits = np.fromfile(p, dtype="<u2").astype("<u4") << 16
    x = bits.view("<f4").reshape(N, C)
    require(np.isfinite(x).all(), "non-finite activation")
    return x


def scores(value, ref):
    a, b = value.astype(np.float64), ref.astype(np.float64)
    delta = np.abs(a - b)
    norms = np.linalg.norm(a), np.linalg.norm(b)
    return dict(
        elements=a.size,
        bit_errors=int(np.count_nonzero(value.view("u4") != ref.view("u4"))),
        max_abs=float(delta.max()),
        relative_l2=float(np.linalg.norm(delta) / norms[1]),
        cosine=float(np.sum(a * b) / (norms[0] * norms[1])),
        outside=int(np.count_nonzero(delta > 2e-5 + 0.008 * np.abs(b))),
    )


def residuals(run, ref, official, recorded, diagnostic=None):
    weights = load(ref / "reference.json")
    require(weights["revision"] == recorded["checkpoint"] == official["revision"], "weight revision")
    require(weights["input"] == recorded["synthetic_hidden"], "source input changed")
    require(
        weights["thresholds"]
        == recorded["source_thresholds"]
        == dict(atol=2.0e-5, rtol=0.008, relative_l2=0.001),
        "tolerances",
    )
    result = {}
    for stage in ("res1", "res2"):
        record = recorded["packages"][stage]["result"]
        require(record["sha256"] == weights["outputs"]["native"][stage], "wrong device digest")
        separate = record.get("readback") == "separate"
        if separate:
            require(diagnostic and run != diagnostic and stage == "res1", "missing intermediate diagnostics")
            require(not (run / stage / "output0.bin").exists(), "unexpected in-band residual read")
        device = bf16((diagnostic if separate else run) / stage / "output0.bin", record["sha256"])
        result[stage] = {}
        for mode in ("bf16", "w8_contiguous"):
            expected = official["comparisons"][mode][stage]
            require(
                expected["sha256"] == weights["outputs"][mode][stage]
                and expected["element_differences"] == 0,
                "unverified Diffusers path",
            )
            ref_x = bf16(ref / f"{mode}-{stage}.bin", expected["sha256"])
            by_group = {
                "all": slice(None),
                "text": slice(0, 32),
                "audio": slice(32, 64),
                "video": slice(64, 320),
            }
            table = {k: scores(device[t], ref_x[t]) for k, t in by_group.items()}
            check = record["reference"]["native_vs_" + mode]
            total = table["all"]
            require(
                total["outside"] == check["outside"]
                and total["bit_errors"] == check["exact_mismatches"]
                and total["max_abs"] == check["max_abs"]
                and abs(total["relative_l2"] - check["relative_l2"]) < 1e-12,
                "inconsistent metric",
            )
            total["pass"] = not total["outside"] and total["relative_l2"] <= 0.001
            result[stage][mode] = table
    return result


def compare(variants):
    expected = variants["batched"]
    summary = {}
    for key, e in variants.items():
        require(
            all(
                e[k] == expected[k]
                for k in (
                    "checkpoint",
                    "synthetic_hidden",
                    "target",
                    "host_operations",
                    "mxm_slots",
                    "logical_mac",
                    "native_bit_differences",
                    "source_thresholds",
                )
            ),
            "mixed conditions",
        )
        require(e["frames"] == (1078 if key == "unfused" else 775), "frame count")
        require(
            e["total"]["cycles"]
            == e["net"]["cycles"]
            + sum(e[k] for k in ("all_host_input", "all_ddr_load", "handoff_store", "pure_wait")),
            "cycle accounting",
        )
        require(e["execution"]["exporter"] == expected["execution"]["exporter"], "ICU formats")
        if key == "frontend":
            require(
                e["execution"]["manifest"] == expected["execution"]["manifest"], "different input packages"
            )
        elif key in ("unfused", "fused"):
            require(e["execution"]["runner"] == variants["frontend"]["execution"]["runner"], "control runner")
        row = {
            k: e[k]
            for k in (
                "execution",
                "frames",
                "mxm_slots",
                "vxm_slots",
                "logical_mac",
                "total",
                "net",
                "first_input",
                "all_host_input",
                "all_ddr_load",
                "handoff_store",
                "pure_wait",
                "diagnostic_readback",
                "net_idle",
                "simultaneous",
            )
        }
        row["packages"] = {}
        for name in STAGES:
            s, t = e["packages"][name], expected["packages"][name]
            require(s["result"] == t["result"] and s["pages"] == t["pages"], f"unmatched {name}")
            if name in ("attention", "ffn") or key == "frontend":
                require(
                    s["nominal_task"] == t["nominal_task"]
                    and s["icu"]["native_images"] == t["icu"]["native_images"],
                    "different arithmetic program",
                )
            row["packages"][name] = dict(
                total=s["total"],
                net=s["net"],
                timing=s["timing"],
                frames=s["icu"]["vxm_frames"],
                isa=s["icu"]["isa"],
                linked_batch=s["linked_batch"],
                store_waves=s["transfers"].get("store_waves"),
                trace=s["trace"],
                output=s["result"]["sha256"],
                runtime_image=s["runtime_image"],
            )
        summary[key] = row
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("run", "ref", "official", "measured", "out"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--diagnostic", type=Path, help="Second invocation with resident output downloads")
    p.add_argument("--controls", nargs=3, metavar=("UNFUSED", "FUSED", "FRONTEND"), type=Path)
    args = p.parse_args()
    primary = load(args.measured)
    review = dict(residuals=residuals(args.run, args.ref, load(args.official), primary, args.diagnostic))
    if args.controls:
        review["windows"] = compare(
            {k: load(f) for k, f in zip(LABELS, [*args.controls, args.measured], strict=True)}
        )
    args.out.write_text(json.dumps(review, indent=2) + "\n", encoding="utf8")
    for k, table in review["residuals"].items():
        print(k, table["bf16"]["all"])
