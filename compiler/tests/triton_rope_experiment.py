"""Attribute RoPE SRAM traffic to actual CModel MEM issues for the seq32 fixture."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

import numpy as np

from qwen2_5_projection_rope_overlap_test import integer_attr, placement_region
from triton_attention_v_experiment import M, H, attention_fixture
from triton_qwen_projection_experiment import fp32, summarize_trace, trace_intervals


REGIONS = {
    "raw_staging": ("rope_staging", "rope_staging_alternate", "rope_staging_mirror"),
    "products": ("rope_product", "rope_product_key"),
    "coefficients": ("rope", "rope_mirror"),
}


def placements(path):
    text = path.read_text(encoding="utf-8")
    result = {}
    for kind, names in REGIONS.items():
        for name in names:
            match = re.search(rf"\b{name} = \{{([^{{}}]*)", text)
            if not match:
                continue
            fields = match[1]
            addresses = range(integer_attr(fields, "base_row"),
                              integer_attr(fields, "base_row")
                              + integer_attr(fields, "instruction_count"))
            bank = integer_attr(fields, "bank")
            slices = re.search(r"\bslices = \[([^\]]*)\]", fields)[1]
            for slice_id in map(int, slices.split(", ")):
                result.setdefault((slice_id, bank), []).append((kind, addresses))
    if not result:
        raise AssertionError(f"{path}: missing RoPE MEM placements")
    return result


def classify(path, regions):
    lines = path.read_text(encoding="utf-8").splitlines()
    qk_line = next(line for line in lines if "ftlpu.schedule.timeline " in line and 'name = "qk"' in line)
    qk, qk_end = (integer_attr(qk_line, field) for field in ("start", "end"))
    phase = None
    issues = {}
    begin = {}
    for line in lines:
        if "ftlpu.schedule.mxm_dequant " in line:
            weight = integer_attr(line, "scale_binding", -1)
            if weight in (2, 3, 4, 5) and weight not in begin:
                # The first weight read can be emitted later in IR order
                # when the scheduler defers an affine weight domain.
                begin[weight] = integer_attr(line, "cycle")
                phase = {2: "q", 3: "k", 4: "v", 5: "o"}[weight]
        if "ftlpu.schedule.mem_transfer " not in line:
            continue
        opcode = re.search(r'\bopcode = "(\w+)"', line)[1]
        binding = integer_attr(line, "address_binding", -1)
        if opcode == "read" and binding in (2, 3, 4, 5):
            current = {2: "q", 3: "k", 4: "v", 5: "o"}[binding]
            if binding not in begin:
                begin[binding] = integer_attr(line, "cycle")
                phase = current
        if phase not in ("q", "k") or opcode not in ("read", "write"):
            continue
        bias = opcode == "read" and binding == (6 if phase == "q" else 7)
        if binding != -1 and not bias:
            continue
        hemi, slice_id, bank = [integer_attr(line, field) for field in ("hemisphere", "slice", "bank")]
        candidates = regions.get((slice_id, bank), ())
        if not candidates and not bias:
            continue
        step = [(integer_attr(line, prefix + "_count", 1),
                 integer_attr(line, prefix + "_interval", 1)) for prefix in ("repeat", "wave", "group")]
        (ni, dt_i), (nj, dt_j), (nk, dt_k) = step
        address = integer_attr(line, "address")
        cycle = integer_attr(line, "cycle")
        di = integer_attr(line, "address_stride", 0)
        dj = integer_attr(line, "wave_address_stride", 0)
        dk = integer_attr(line, "group_address_stride", 0)
        block = integer_attr(line, "outer_group_size", 0)
        within = integer_attr(line, "outer_inner_stride", 0)
        across = integer_attr(line, "outer_group_stride", 0)
        for k in range(nk):
            da = (k // block * across + k % block * within) if block else k * dk
            for j in range(nj):
                for i in range(ni):
                    row = address + da + j * dj + i * di
                    start = cycle + i * dt_i + j * dt_j + k * dt_k
                    if start >= qk:
                        continue
                    if bias:
                        issues[hemi, slice_id, bank, opcode, start] = f"{phase}_bias_read"
                        continue
                    for kind, addresses in candidates:
                        if row in addresses:
                            key = (hemi, slice_id, bank, opcode, start)
                            label = f"{phase}_{kind}_{opcode}"
                            if key in issues and issues[key] != label:
                                raise AssertionError(f"ambiguous RoPE transfer {key}")
                            issues[key] = label
    return issues, qk, qk_end


def inspect(schedule, stream, trace):
    _, staging_rows = placement_region(stream.read_text(encoding="utf-8"), "rope_staging")
    expected, qk, qk_end = classify(schedule, placements(stream))
    with trace.open(encoding="utf-8", newline="") as file:
        events = list(csv.DictReader(file))
    invocation, = (event for event in events if event["resource"] == "Session.Invocation")
    start = int(invocation["start"])
    found = {}
    qk_consumed = None
    for event in events:
        resource = event["resource"].split(".")
        if resource[-1] == "Compute" and resource[0] == "MXM":
            logical = int(event["start"]) - start
            if qk <= logical < qk_end:
                qk_consumed = logical if qk_consumed is None else min(qk_consumed, logical)
        if resource[0] != "MEM" or resource[-1] not in ("Read", "Write"):
            continue
        hemi = "EW".index(resource[1])
        info = re.search(r"slice=(\d+) bank=(\d+)", event["detail"])
        slice_id, bank = int(info[1]), int(info[2])
        prefix = (hemi, slice_id, bank, resource[-1].lower())
        for interval in trace_intervals(event):
            for absolute in interval:
                key = (*prefix, absolute - start)
                if key in expected:
                    found[key] = expected[key]
    missing = Counter(expected[key] for key in expected.keys() - found.keys())
    return dict(
        invocation_cycles=int(invocation["end"]) - start,
        qk_stage_start=qk, qk_first_compute=qk_consumed,
        staging_rows=staging_rows,
        rope_issues=dict(Counter(found.values())), unmatched_schedule_issues=dict(missing),
        **summarize_trace(trace),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True,
                        help="write the deterministic shared fixture and compute the independent reference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("cases", type=Path, nargs="+")
    args = parser.parse_args()
    args.reference_dir.mkdir(parents=True, exist_ok=True)
    reference = attention_fixture(args.reference_dir)
    baseline = None
    result = {}
    for case in args.cases:
        trace = case / "execution.csv"
        bits = np.fromfile(case / "result.0.bin", dtype="<u2").reshape(M, H)
        if baseline is None:
            baseline = bits
        actual = fp32(bits)
        record = inspect(case / "attention.schedule.mlir", case / "attention.stream.mlir", trace)
        record["nrmse"] = float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))
        record["bf16_differences"] = int(np.count_nonzero(bits != baseline))
        record["binary_bytes"] = (case / "attention.ftlpu").stat().st_size
        result[case.name] = record
        print(case.name, json.dumps(record, sort_keys=True))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
