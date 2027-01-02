"""Run against a full S320 static export containing interleaved softmax heads.

python -B compiler/tests/h3_softmax_column_test.py PATH_TO_STATIC_EXPORT

For strict wiring diagnostics before head interleaving, pass --strict-only.
The default regression still requires a fused probability and score.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import h3_qk_static_trace as trace


def check_strict(icu, columns, frames, mixed, root):
    import h3_strict_columns as strict

    programs = list(trace.rows(icu/"vxm_program.csv"))
    logical = trace.operand_rows(icu, trace.graph_plan(root), trace.rows)
    trains = strict.memory_trains(icu, logical)
    names = {}
    nodes = trace.graph_plan(root)["nodes"]
    pairs, shared = strict.dual_heads(nodes)
    replay = strict.replayed_exponents(shared)
    for node in nodes:
        if "nominal_start" not in node:
            continue
        edge, name = node["nominal_start"], node["name"]
        if edge in shared:
            k, heads = shared[edge]
            names[edge] = strict.dual_label(k, heads[0])
            continue
        if name.endswith((".max", ".sum")) and ".softmax." in name:
            name = names[edge]+"+"+name.rsplit(".", 1)[1]
        names[edge] = name

    def column(stage, op, *, fusion=False, src=None, dtype=None):
        return next(c for edge, ops in frames.items() if names[edge].endswith(stage)
                    and (edge in mixed) == fusion for c in ops if c["operation"] == op
                    and (src is None or c["lhs_source"] == src)
                    and (dtype is None or c["output_format"] == dtype))

    score = column(".scale+max", "Max", fusion=bool(mixed))
    prob = column(".scale+max" if mixed else ".prob", "Multiply",
                  fusion=bool(mixed), dtype="BF16")
    exp = column(".exp+sum", "Exp")
    feedback = column(".exp+sum", "Add")
    factor = column(".factor", "Rsqrt")
    inv = column(".inverse", "Reciprocal")
    rotate = column(".rotate", "Add")
    rejects = [
        (factor, "op_code", "10"), (factor, "issue_offset", "1024"),
        (inv, "operation", "Exp"), (inv, "lhs_format", "BF16"),
        (exp, "lhs_delay", "1"), (exp, "lhs_hops", "2"),
        (exp, "op_code", "10"), (feedback, "rhs_source", "None"),
        (feedback, "output_pair", "1"), (feedback, "rhs_format", "BF16"),
        (score, "lhs_source_offset", "1"), (score, "rhs_hops", "1"),
        (prob, "output_format", "FP32"), (prob, "rhs_index", "4"),
        (rotate, "rhs_format", "FP32"), (rotate, "result_offset", "1"),
        (programs[0], "word_offset", "4"), (programs[-1], "word_count", "1"),
    ]
    binding_rejects = 0
    if pairs:
        # Challenge each distinct return path on the actual second head.
        seen = set()
        fifo_sides = trace.probability_fifo_sides(root)
        for t, (k, pair) in shared.items():
            first = int(frames[t][0]["first_column"])
            if (k == 0 and len(pair) == 4) or t in replay:
                if ("replay", k) in seen:
                    continue
                seen.add(("replay", k))
                for lane, head in enumerate(pair):
                    branch = [c for c in frames[t] if strict.dual_lane(
                        k, int(c["column"]), first, len(pair), replay=t in replay) == lane]
                    if k == 0:
                        verify_branch = strict.quad_max_wiring
                        src, dst = strict.quad_max_ports(lane ^ 2)
                        changes = [(branch[0], "lhs_index", str(src)),
                                   (branch[1], "output_pair", str(dst))]
                    else:
                        verify_branch = strict.replay_exp_wiring
                        changes = [(branch[0], "lhs_index", str(2*(lane ^ 1))),
                                   (branch[1], "rhs_index", "4" if lane else "14"),
                                   (branch[2], "rhs_bits", "1065353216"),
                                   (branch[4], "rhs_index", branch[1]["column"]),
                                   (branch[6], "rhs_index", branch[4]["column"])]
                    changes.append((branch[0], "rhs_bits", "1056964608"))
                    # Revalidate the semantic DAG without relying on a raw
                    # packet mismatch to detect an incorrect recomputation.
                    verify_branch(branch, lane)
                    for field, key, value in changes:
                        if field[key] == value:
                            raise ValueError(f"unchanged repeated scale mutation {key}")
                        with patch.dict(field, {key: value}):
                            try:
                                verify_branch(branch, lane)
                            except ValueError:
                                binding_rejects += 1
                            else:
                                raise ValueError(f"invalid repeated scale accepted h{head} {key}")
                continue
            if len(pair) == 4:
                if "quad" in seen:
                    continue
                seen.add("quad")
                for lane, head in enumerate(pair):
                    branch = [c for c in frames[t] if strict.dual_lane(
                        k, int(c["column"]), first, len(pair)) == lane]
                    side = fifo_sides[head]
                    strict.quad_probability_wiring(branch, lane, side)
                    src, = (c for c in branch if c["operation"] == "Multiply")
                    dst, = (c for c in branch if c["operation"] == "Bypass")
                    # A same-side SR swap must fail even if it describes
                    # another valid branch on this PC.
                    other_src, other_dst = strict.quad_probability_ports(lane ^ 2)
                    rejects.extend([(src, "lhs_index", str(other_src)),
                                    (src, "rhs_index", str(other_src+2)),
                                    (dst, "output_pair", str(other_dst))])
                    try:
                        strict.quad_probability_wiring(branch, lane, "E" if side == "W" else "W")
                    except ValueError as exc:
                        if str(exc) != "incorrect four-head probability FIFO side":
                            raise
                    else:
                        raise ValueError("accepted opposite four-head probability FIFO")
                    binding_rejects += 1
                continue
            side = fifo_sides[pair[1]] if k == 3 else None
            if (k, first, side) in seen:
                continue
            seen.add((k, first, side))
            branch = [c for c in frames[t] if strict.dual_lane(k, int(c["column"]), first) == 1]
            src, = (c for c in branch if c["lhs_source"] == "Stream")
            rejects.append((src, "lhs_index", "0"))
            if k == 2:
                reread, = (c for c in branch if c["rhs_source"] == "Stream")
                rejects.append((reread, "rhs_index", "2"))
                rejects.append((reread, "rhs_source_offset", src["lhs_source_offset"]))
                continue
            out, = (c for c in branch if strict.reduced(c) or (k == 3 and c["emit"] == "1"))
            rejects.append((out, "output_pair", "4" if k == 3 else "6"))
            if k == 3:
                # A valid noncolliding output is still wrong if the FIFO
                # consumes the other hemisphere. Check this independently
                # of raw packet matching and the store-train audit.
                src_pair = int(src["lhs_index"])
                ports = (2 if src_pair == 12 else 4, src_pair)
                strict.dual_wiring(branch, k, 1, True, ports, prob_side=side)
                other = "W" if side == "E" else "E"
                rejects.append((out, "output_pair", "0" if other == "W" else "5"))
                try:
                    strict.dual_wiring(branch, k, 1, True, ports, prob_side=other)
                except ValueError as exc:
                    if str(exc) != "incorrect strict op or output":
                        raise
                else:
                    raise ValueError("accepted opposite probability FIFO")
                binding_rejects += 1
        b = {strict.dual_label(2, right) for _, right in pairs}
        op = next((c for t, ops in frames.items() if names[t] in b for c in ops if c["column"] == "0"), None)
        if op:
            rejects.append((op, "lhs_index", "0"))
        independent = {strict.dual_label(3, right) for _, right in pairs}
        solo = next((c for t, ops in frames.items() if t not in shared and names[t] in independent
                     for c in ops if c["lhs_source"] == "Stream"), None)
        if solo:
            rejects.append((solo, "lhs_index", "0"))
    with patch.object(strict, "memory_trains", return_value=trains):
        def verify():
            strict.audit(icu, logical, programs, columns, names, shared)

        verify()
        for op, key, value in rejects:
            if op[key] == value:
                raise ValueError(f"unchanged strict mutation {key}")
            with patch.dict(op, {key: value}):
                try:
                    verify()
                except ValueError:
                    continue
                raise ValueError(f"accepted corrupt strict PC {op['pc']} {key}")
        output = next(c for edge, ops in frames.items() if names[edge].endswith(".inverse") for c in ops
                      if c["emit"] == "1" and c["output_pair"] == "4")
        edge = int(output["accept_cycle"])+int(output["result_offset"])
        port = (False, "E", 8, edge)
        with patch.dict(trains[0], {port: []}):
            try:
                verify()
            except ValueError as exc:
                if "NVX2 MEM train" not in str(exc):
                    raise
            else:
                raise ValueError("accepted missing strict MEM store")
        rejected = len(rejects)+1
        inverse = next((t for t, (k, _) in shared.items() if k == 2), None)
        if inverse is not None:
            reread, = (c for c in frames[inverse] if c["rhs_source"] == "Stream"
                       and c["rhs_index"] in ("10", "14"))
            edge = inverse + int(reread["rhs_source_offset"])
            (_, _, _, meta), = trains[0][True, "W", 2*int(reread["rhs_index"]), edge]
            with patch.dict(meta, ordinary_scalar=False):
                try:
                    verify()
                except ValueError as exc:
                    if str(exc) != "delayed or repeated SUM read":
                        raise
                else:
                    raise ValueError("accepted delayed repeated SUM read")
            rejected += 1
        queues = defaultdict(list)
        for edge, ops in frames.items():
            if edge in replay or (edge in shared and shared[edge][0] == 0 and len(shared[edge][1]) == 4):
                for side in ("East", "West"):
                    queues[side, "sum" if edge in replay else "max"].extend(
                        strict.replay_refills(trains[0], ops, edge not in replay, side[0]))
                continue
            if names[edge].endswith(".exp+sum"):
                queues["West", "sum"].extend(strict.west_exp_reuse(trains[0], ops))
            if edge in shared and shared[edge][0] in (0, 1):
                score = shared[edge][0] == 0
                queues["East", "max" if score else "sum"].extend(
                    strict.exp_reuse(trains[0], ops, "E", score=score))
        for (side, _), uses in queues.items():
            if not uses:
                continue
            key, load, store = min(uses, key=lambda q: strict.check_west_refill(*q, side))
            # Keep the real input, scalar queue and byte plane. Exercise
            # the exact bound, then reduce its refill interval by one cycle.
            legal = int(load["end_cycle"])+1+19+12
            if strict.check_west_refill(key, load, dict(store, start_cycle=str(legal))) != 31:
                raise ValueError("incorrect West softmax refill boundary")
            with patch.dict(store, start_cycle=str(legal-1), end_cycle=str(legal-1)):
                try:
                    verify()
                except ValueError as exc:
                    if str(exc) != f"{side} softmax queue {key} refill gap 30 < 31":
                        raise
                else:
                    raise ValueError("accepted short softmax queue refill")
            rejected += 1
    print(f"{len(mixed)} paired strict frames, {len(shared)} shared phases, "
          f"{sum(map(len, queues.values()))} reused queues checked, "
          f"{rejected + binding_rejects} invalid exports rejected")


def check(root, *, strict_only=False):
    icu = root / "icu"
    data = trace.read_plan(root, icu, full=True, strict_columns=strict_only)
    trace.check_full_attention(data, root, icu)
    frames = defaultdict(list)
    original = trace.rows
    logical = trace.operand_rows(icu, trace.graph_plan(root), original)
    columns = list(logical(icu / "vxm_columns.csv"))
    for op in columns:
        frames[int(op["accept_cycle"])].append(op)
    mixed = set(data["stats"]["paired_score_accepts"])
    if not mixed and not data["stats"].get("dual_softmax_heads") and not strict_only:
        raise ValueError("need an interleaved softmax export")
    if "strict_columns" in data["stats"]:
        return check_strict(icu, columns, frames, mixed, root)
    pair = frames[min(mixed)]

    def operations(*names):
        return next(ops for ops in frames.values()
                    if tuple(x["operation"] for x in ops) == names)

    score = operations("Multiply", "Bypass", "Max")
    exp = operations("Subtract", "Multiply", "Exp", "Multiply", "Bypass", "Add")
    west = next(ops for ops in frames.values() if ops[0]["operation"] == "Subtract"
                and ops[0]["lhs_source"] == "Stream" and ops[0]["lhs_index"] == "8")
    cases = [
        (score[1], "column", "2", "invalid physical softmax columns"),
        (score[2], "lhs_index", "1", "incorrect softmax operand index"),
        (score[2], "rhs_index", "2", "incorrect softmax operand index"),
        (exp[3], "rhs_source", "Stream", "incorrect softmax operand source"),
        (exp[-1], "lhs_index", "7", "incorrect softmax operand index"),
        (exp[-1], "column", "8", "invalid physical softmax columns"),
        (pair[0], "rhs_index", "4", "incorrect softmax operand index"),
        (pair[1], "lhs_format", "FP32", "incorrect softmax operand precision"),
        (pair[2], "column", "4", "invalid paired probability or score columns"),
        (pair[2], "lhs_index", "0", "incorrect softmax operand index"),
        (pair[3], "lhs_index", "0", "incorrect softmax operand index"),
        (pair[4], "rhs_index", "3", "incorrect softmax operand index"),
        (pair[4], "output_pair", "6", "incorrect NVX2 softmax chain"),
        (west[0], "rhs_index", "2", "incorrect softmax operand index"),
        (west[0], "lhs_delay", "1", "incorrect softmax operand arrival"),
    ]

    # Keep the exported program unchanged. Only the requested raw field
    # differs per trial. Reuse decoded MEM evidence across the mutations.
    cache = {icu / "vxm_columns.csv": columns}

    def cached(path):
        if path not in cache:
            cache[path] = list(original(path))
        return iter(cache[path])

    with patch.object(trace, "rows", cached):
        trace.check_full_attention(data, root, icu)
        for op, key, value, message in cases:
            if op[key] == value:
                raise ValueError(f"unchanged mutation {key}")
            with patch.dict(op, {key: value}):
                try:
                    trace.check_full_attention(data, root, icu)
                except ValueError as error:
                    if str(error) != message:
                        raise
                else:
                    raise ValueError(f"accepted corrupted PC {op['pc']} {key}")
    print(f"{len(mixed)} paired frames checked, {len(cases)} invalid exports rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--page-hold", action="store_true")
    parser.add_argument("--strict-only", action="store_true",
                        help="diagnose strict NVX2 wiring independently of interleaved-head coverage")
    args = parser.parse_args()
    check(args.root, strict_only=args.strict_only)
