"""Validate the H3 S320 block-0 FFN two-process Plan replay on MAX.

Pass the directory containing plan.mlir and images/graph_plan.json. With
--executed also require a completed, bit-exact run and its physical artifacts.
"""
import argparse
import csv
import json
from pathlib import Path
import re


def runtime_overlap(directory):
    """Separate W1 and W2 using complete physical Compute bursts, not wall-clock offsets."""
    from collections import Counter
    import numpy as np

    run = directory / "run"
    summary = json.loads((run / "acceptance.json").read_bytes())
    util = summary["utilization"]
    cycles = util["input_to_output_ready"]["end_cycle_exclusive"]
    compute = np.zeros(cycles, dtype=np.uint8)
    vector = np.zeros(cycles, dtype=np.uint8)
    wait = np.zeros(cycles, dtype=bool)
    invocation = np.zeros_like(wait)
    bursts = Counter()
    launches = {f"MXM.{side}{unit}.Compute": [] for side in "EW" for unit in range(2)}
    with (run / "runtime.pipeline.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["resource"]
            if re.fullmatch(r"MXM\.[EW][01]\.Compute", name):
                mask = compute
            elif re.fullmatch(r"VXM\.C\d+", name) and "native arithmetic" in row["detail"]:
                mask = vector
            elif name == "ICU.PageReadyWait":
                mask = wait
            elif name == "Session.Invocation":
                mask = invocation
            else:
                continue
            for j in range(int(row["outer_count"])):
                for i in range(int(row["inner_count"])):
                    if i == j == 0 and int(row["skip_first"]):
                        continue
                    d = j * int(row["outer_interval"]) + i * int(row["inner_interval"])
                    start, end = int(row["start"]) + d, int(row["end"]) + d
                    if mask is compute:
                        bursts[start, end] += 1
                        launches[name].append((start, end))
                    if mask is compute or mask is vector:
                        mask[start:end] += 1
                    else:
                        mask[start:end] = True
    # The activation prefix may overlap W2, but W1 must finish using its
    # accumulator before the first W2 reduction. Never cut a Compute burst.
    w1_slots = 320 * ((5376+319)//320) * ((28672+319)//320)
    used = last = 0
    boundary = None
    for (start, end), n in sorted(bursts.items()):
        if used == w1_slots:
            if last > start:
                raise ValueError("ambiguous projection boundary")
            boundary = start
            break
        used += (end-start) * n
        last = max(last, end)
    if boundary is None or compute.max() > 4 or vector.max() > 16:
        raise ValueError("unexpected physical topology or incomplete W1")
    # W1 has 22 complete four-column groups, followed by a short group.
    # Match the last physical K burst by ordinal, across all four MXMs.
    groups, blocks = 28672 // 1280, (5376 + 319) // 320
    last_k = []
    for unit in launches.values():
        spans = sorted((start, end) for start, end in unit if end <= boundary)
        if len(spans) < groups * blocks or any(end - start != 320 for start, end in spans):
            raise ValueError("missing or truncated MXM burst in W1")
        last_k.append(spans[blocks-1:groups*blocks:blocks])
    concurrent = sum(len(set(group)) == 1 for group in zip(*last_k))
    both = (compute != 0) & (vector != 0)
    idle = (compute == 0) & (vector == 0) & invocation & ~wait
    net = invocation & ~(wait & (compute == 0) & (vector == 0))
    if int(net.sum()) != util["compute_window"]["cycles"]:
        raise ValueError("trace and acceptance window disagree")
    if int(both.sum()) != util["compute_and_vxm_cycles"]:
        raise ValueError("trace and overlap summary disagree")
    return {"w1_concurrent_last_k": concurrent, "w2_first_compute": boundary, "w1_vector_overlap": int(both[:boundary].sum()),
            "w2_vector_overlap": int(both[boundary:].sum()), "overlap": int(both.sum()),
            "net_idle": int(idle.sum()), "net_cycles": int(net.sum()),
            "idle_before_first_w2_compute": int(idle[:boundary].sum()),
            "idle_from_first_w2_compute": int(idle[boundary:].sum()),
            "net_before_first_w2_compute": int(net[:boundary].sum()),
            "net_from_first_w2_compute": int(net[boundary:].sum()),
            "four_mxm_and_vector": int(((compute == 4) & both).sum())}


def check(directory, executed=False):
    images = directory / "images"
    plan = (directory / "plan.mlir").read_text(encoding="utf8")
    tasks = json.loads((images / "manifest.json").read_bytes())
    graph = json.loads((images / "graph_plan.json").read_bytes())
    nodes = graph["nodes"]
    w2 = [n for n in nodes if n["name"].startswith("ffn.w2.columns")]
    products = [n for n in nodes if n["name"].endswith(".product")]
    if len(tasks) != 1 or tasks[0]["vxm_commands"] != 135:
        raise ValueError("expected one invocation with all 45 three-command activation tiles")
    cadence = "activation_k_pages" in plan
    w1 = [n for n in nodes if n["name"].startswith("ffn.w1.columns")]
    if cadence:
        partitions = re.findall(r"activation_k_pages = array<i64: ([0-9, ]+)>", plan)
        balanced = partitions == ["1920, 960, 1600, 960"]
        if not balanced and partitions != ["1920, 960, 1920, 640"]:
            raise ValueError("unexpected interleaved K partition")
        wide = "product_scratch_planes" in plan
        heads = 4 if wide else 2
        if plan.count("opens_window = true") != 87 or plan.count(f"product_heads = {heads}") != 45:
            raise ValueError("missing paired activation or reduction overlap windows")
        if wide and (not balanced or plan.count("product_scratch_planes = array<i64: 4, 2, 2>") != 45):
            raise ValueError("missing four-head scratch ports")
        scales = [p["shape"][0] for p in graph["input_sources"]
                  if p["dtype"] == "bf16" and p["shape"][-1] == 320]
        if len(scales) != 5 or max(scales) > 512 or sum(scales) != 17 * 90 + 45 * 18:
            raise ValueError("incorrect coalesced block-scale inputs")
    offsets = (0, 1920, 2880, 4480 if balanced else 4800) if cadence else (0, 1920, 3840)
    if len(w2) != 20 or len(w1) != 23 * len(offsets) or tasks[0]["weight_page_uses"] != len(w1) + len(w2):
        raise ValueError("incorrect W1/W2 page counts")
    pages = [tuple(map(int, re.search(r"columns(\d+)\.kpage(\d+)", n["name"]).groups())) for n in w1]
    columns = [c for c, k in pages if k == 0]
    if sorted(columns) != list(range(0, 28672, 1280)) or pages != [(c, k) for c in columns for k in offsets]:
        raise ValueError("W1 accumulator order or K offsets changed")
    expected = [(n, k) for n in range(0, 5376, 1280) for k in range(0, 14336, 3840)]
    actual = [tuple(map(int, re.search(r"columns(\d+)\.kpage(\d+)", n["name"]).groups())) for n in w2]
    if actual != expected:
        raise ValueError("changed W2 reduction order or page dimensions")
    if len(products) != 45 or plan.count("read_projection_words") != 45 * 5:
        raise ValueError("incomplete direct K-word handoffs")
    for n in w2:
        if not any(p.get("strategy") == "captured_fifo_words" and p["copied_vectors"] == 0
                   for p in n["access_plans"]):
            raise ValueError("unexpected activation staging at " + n["name"])
    # The first three prefixes consume 12, 24 and 36 complete words. The
    # last one also requires both transpose passes for the padded final word.
    for j, page in enumerate(w2[:4]):
        start = page["nominal_start"]
        if any(n["nominal_end"] > start for n in products[:12*(j+1)]):
            raise ValueError("projection reads before the corresponding product is ready")
    # The physical calendar can defer a multiply beyond the page.
    # Require its SiLU or the multiply to overlap each early W2 window.
    for page in w2[:3]:
        if not any(page["nominal_start"] < op["nominal_end"] and op["nominal_start"] < page["nominal_end"]
                   for op in nodes if op["name"].endswith((".silu", ".product"))):
            raise ValueError("lost activation overlap at " + page["name"])
    if executed:
        run = directory / "run"
        accepted = json.loads((run / "acceptance.json").read_bytes())
        if accepted["status"] != "passed" or accepted["numeric"]["native"]["bf16_bit_differences"]:
            raise ValueError("BF16 output differs from the independent W8 reference")
        if (run / "output0.bin").stat().st_size != 320 * 5376 * 2:
            raise ValueError("incomplete output")
        with (run / "task0/icu/vxm_program.csv").open(encoding="utf-8-sig", newline="") as f:
            commands = list(csv.DictReader(f))
        if len(commands) != 135 or not all(int(op["flags"]) == 6 for op in commands):
            raise ValueError("incomplete resident VXM command stream")
        for path in ("runtime.pipeline.csv", "task0/actual.runtime.ftlpu"):
            if not (run / path).stat().st_size:
                raise ValueError("missing runtime evidence: " + path)
        overlap = runtime_overlap(directory)
        if "paired_activation_ports" in plan:
            if plan.count("paired_planar_drain = true") != 22 or overlap["w1_concurrent_last_k"] != 22:
                raise ValueError("last K bursts were not concurrent on every full W1 group")
        if not overlap["w2_vector_overlap"]:
            raise ValueError("no W2/VXM overlap in device trace")
        (run / "handoff.json").write_text(json.dumps(overlap, indent=2) + "\n", encoding="utf8")
        print(overlap)
    print("PASS S320 FFN segmented W2 handoff", "and execution" if executed else "(compile only)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--executed", action="store_true")
    args = parser.parse_args()
    check(args.directory, args.executed)
