"""Negative tests for phase-aware QK readiness on a complete MAX static export."""
import argparse
import re
from pathlib import Path

from h3_qk_static_trace import (check_mixed_raw_port, check_mixed_raw_streams, direct_programs,
                                graph_plan, head_operands, page_windows, page_guard, audit_shared_pages,
                                physical_trains, text_file, verify_raw_loads, verify_score_arrivals)


def check(root, require_split):
    graph = graph_plan(root)
    text = text_file(root / "decoder_layer.schedule.mlir")
    if page_guard() == 1:
        audit_shared_pages(root, root/"icu", page_windows(text))
    ends = {n: int(t) for t, n in re.findall(r'end = (\d+) : i64, name = "([^"]+)", start = ', text)}
    nodes = {n["name"]: n for n in graph["nodes"]}
    homes = {r["name"]: r for r in graph["memory_resource_allocations"]}
    issued = head_operands(root/"icu")[3]
    direct = direct_programs(graph, physical_trains(root/"icu", page_windows(text)))
    verify_raw_loads(direct.values())
    rejected = 0

    def reject(callback, *args):
        nonlocal rejected
        try:
            callback(*args)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("accepted invalid physical input")

    # SL0 is clear in each example. At SL19 the raw tail meets
    # the ordinary write unless both skew and column distance are paid.
    for byte in ("E6", "E7"):
        reject(check_mixed_raw_port, "W", byte, 0, 320, 1, 4, 360, 1)
        assert check_mixed_raw_port("W", byte, 0, 320, 1, 4, 361, 1) == 0
    print(check_mixed_raw_streams(issued, direct.values()))
    splits = []
    for h in range(56):
        name = f"joint.b0.h{h}.q0.qk0"
        info, train = nodes[name], direct[name]
        ids = [f"{operand}_mm_rope.t0.h{h}.token_major" for operand in "qk"]
        caps = [(nodes[key], ends[key]) for key in ids]

        def check_score(captures):
            return verify_score_arrivals(train, info, captures, homes, issued)

        q, k = check_score(caps)
        if caps[1][1] > info["start"]:
            splits.append((h, q, caps[1][1], k))
        reject(check_score, [(caps[0][0], q+1), caps[1]])
        reject(check_score, [caps[0], (caps[1][0], k-39)])
        reject(check_score, [caps[0], (caps[1][0], k+1)])
        # Missing, duplicated or swapped planes cannot be proved by
        # the aggregate node window, even though every time is unchanged.
        for node, _ in caps:
            home = homes[f"graph.{node['node']}:0"]
            old = home["slices"]
            try:
                for bad in [old[:1], old[:1]*2, old[::-1]]:
                    home["slices"] = bad
                    reject(check_score, caps)
            finally:
                home["slices"] = old

    if require_split and not splits:
        raise AssertionError("expected a Q preload while K is still being captured")
    # Test the physical port independently of which WS buffer is selected.
    for side in (0, 1):
        pair = sorted((row for row in direct.values() if row[0]//2 == side),
                      key=lambda row: int(row[2]["start"]))[:2]
        a, b = pair
        def shifted(distance):
            return (b[0], b[1], dict(b[2], start=int(a[2]["start"])+distance), b[3], b[4])
        reject(verify_raw_loads, (a, shifted(319)))
        verify_raw_loads((a, shifted(320)))
    print(f"{len(direct)} raw loads, {rejected} invalid cases rejected, split phases {splits}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-split", action="store_true")
    parser.add_argument("--page-hold", action="store_true")
    opts = parser.parse_args()
    check(opts.root, opts.require_split)
