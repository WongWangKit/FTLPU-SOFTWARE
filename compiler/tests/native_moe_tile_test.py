"""End-to-end Qwen-style expert template with no checkpoint dependency."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from qwen3_next_moe_lowering_test import compare, rows


def bf16(values):
    bits = values.astype("<f4").view("<u4")
    return ((bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view("<f4")


def fixture(work, intermediate, h=32, tokens=5):
    # Nonuniform routing, a tail row, and a shared expert on every token.
    experts = 4
    rng = np.random.default_rng(37)
    x = bf16(rng.normal(0, 0.25, (tokens, h)))
    x[:, h - 32:h - 28] = [[4, 3, 2, 1], [1, 2, 4, 3], [4, 2, 3, 1], [2, 3, 4, 1], [4, 2, 1, 3]][:tokens]
    router = np.eye(experts, h, k=h - 32, dtype="<f4") / 8
    gate_up = bf16(rng.normal(0, 0.0625, (experts + 1, 2 * intermediate, h)))
    down = bf16(rng.normal(0, 0.0625, (experts + 1, h, intermediate)))
    shared = bf16(rng.normal(0, 0.0625, h))
    with (work / "operands.bf16").open("wb") as stream:
        for tensor in (x, router, gate_up[:-1], down[:-1], gate_up[-1], down[-1], shared):
            (tensor.view("<u4") >> 16).astype("<u2").tofile(stream)

    logits = bf16(x @ router.T)
    ids = np.argsort(-logits, axis=1)[:, :2]
    selected = np.take_along_axis(logits, ids, axis=1)
    weights = np.exp(selected - selected.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    shared_weight = 1 / (1 + np.exp(-bf16(x @ shared)))

    def expert(i):
        gate, up = np.split(bf16(x @ gate_up[i].T), 2, axis=1)
        hidden = bf16(gate / (1 + np.exp(-gate)) * up)
        return bf16(hidden @ down[i].T), hidden

    output = shared_weight[:, None] * expert(-1)[0]
    for i in range(experts):
        output += ((ids == i) * weights).sum(axis=1, keepdims=True) * expert(i)[0]
    np.savez(work / "reference.npz", ids=ids, logits=selected, weights=weights,
             shared=shared_weight, experts=experts, output=bf16(output))
    return np.stack([expert(i)[1] for i in range(experts + 1)])


def kernel(intermediate, experts=4, h=32, tokens=5, k=2):
    return f"""module {{
  func.func @moe(%x: tensor<{tokens}x{h}xbf16>, %r: tensor<{experts}x{h}xbf16>, %gu: tensor<{experts}x{2 * intermediate}x{h}xbf16>,
                 %d: tensor<{experts}x{h}x{intermediate}xbf16>, %sgu: tensor<{2 * intermediate}x{h}xbf16>, %sd: tensor<{h}x{intermediate}xbf16>,
                 %s: tensor<1x{h}xbf16>) -> tensor<{tokens}x{h}xbf16> {{
    %y = "ftlpu.kernel.moe"(%x, %r, %gu, %d, %sgu, %sd, %s) {{
      k = {k} : i64, score_function = "softmax", group_reduce = "none",
      groups = 1 : i64, top_groups = 1 : i64, choice_bias = false, normalize = true,
      routed_scale = 1.0 : f32, shared_expert = "sigmoid"
    }} : (tensor<{tokens}x{h}xbf16>, tensor<{experts}x{h}xbf16>, tensor<{experts}x{2 * intermediate}x{h}xbf16>, tensor<{experts}x{h}x{intermediate}xbf16>,
         tensor<{2 * intermediate}x{h}xbf16>, tensor<{h}x{intermediate}xbf16>, tensor<1x{h}xbf16>) -> tensor<{tokens}x{h}xbf16>
    return %y : tensor<{tokens}x{h}xbf16>
  }}
}}
"""


def grouped_fixture(work, experts, k, h, f, tokens):
    # Distinct winners from different router panels, with a tie across
    # panels. Non-selected rows are zero. Only the live FFNs are needed
    # to build the independent dense reference, even for a 3 GiB operand.
    rng = np.random.default_rng(116)
    x = bf16(rng.normal(0, 0.1, (tokens, h)))
    x[:, :tokens] = np.eye(tokens, dtype="<f4")
    router = np.zeros((experts, h), dtype="<f4")
    for token in range(tokens):
        winners = (np.linspace(experts - 1, 1, k, dtype=int) - token * 13) % experts
        if tokens == 32:
            # Vary the winners and their order inside a hot set. At full H
            # the partial-sum SRAM forces this set across multiple groups.
            hot = np.linspace(experts - 1, 1, k + 2, dtype=int)
            winners = np.roll(hot, token)[:k]
        router[winners, token] = np.arange(k, 0, -1) / 8
        router[winners[1], token] = router[winners[0], token]
    scores = bf16(x @ router.T)
    ids = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    logits = np.take_along_axis(scores, ids, axis=1)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    shared_gate = bf16(rng.normal(0, 0.05, h))
    shared = 1 / (1 + np.exp(-bf16(x @ shared_gate)))
    output = np.zeros_like(x)
    mid = {}
    with (work / "operands.bf16").open("wb") as stream:
        def put(word, tensor):
            stream.seek(2 * word)
            (tensor.view("<u4") >> 16).astype("<u2").tofile(stream)
        put(0, x)
        put(tokens * h, router)
        base = (tokens + experts) * h
        matrix = h * f
        for e in [*map(int, np.unique(ids)), experts]:
            gate_up = bf16(rng.normal(0, 0.04, (2 * f, h)))
            down = bf16(rng.normal(0, 0.04, (h, f)))
            gu_pos = 2 * e if e < experts else 3 * experts
            d_pos = 2 * experts + e if e < experts else 3 * experts + 2
            put(base + gu_pos * matrix, gate_up)
            put(base + d_pos * matrix, down)
            gate, up = np.split(bf16(x @ gate_up.T), 2, axis=1)
            mid[e] = bf16(gate / (1 + np.exp(-gate)) * up)
            scale = shared if e == experts else ((ids == e) * weights).sum(axis=1)
            output += scale[:, None] * bf16(mid[e] @ down.T)
        put(base + 3 * (experts + 1) * matrix, shared_gate)
    np.savez(work / "reference.npz", ids=ids, logits=logits, weights=weights,
             shared=shared, experts=experts, output=bf16(output))
    return mid


def run_grouped(args, work, experts, k, h, f, tokens, *, session=False):
    result = compile_case(args, work, f, experts, h, tokens, k)
    assert result.returncode == 0, result.stderr
    expected = grouped_fixture(work, experts, k, h, f, tokens)
    command = [args.runner, work / "moe.ftlpu", work / "operands.bf16", work]
    if session:
        activation = work / "hidden.bf16"
        with (work / "operands.bf16").open("rb") as stream:
            activation.write_bytes(stream.read(tokens * h * 2))
        command.extend(["--session", activation])
    subprocess.run(command, check=True)
    check_grouped(work, experts, k, h, f, tokens, expected)


def check_grouped(work, experts, k, h, f, tokens, expected):
    compare(work / "reference.npz", work)
    stats = json.loads((work / "cycles.json").read_text())
    ids = np.load(work / "reference.npz")["ids"]
    start, reads, transfers, hits = 0, 1, 0, 0
    cached = set()
    for size, pages in zip(stats["group_tokens"], stats["group_pages"]):
        active = set(ids[start:start + size].ravel())
        assert len(active) <= 24
        reads += len(active - cached)
        cached = active
        vectors = 6 * f * (h // 32) + 4 * pages + 64 * (pages - 1)
        transfers += (len(active) + 1) * vectors * 32
        hits += (size * (k + 1) - len(active) - 1) * pages
        start += size
    assert stats["expert_operand_bytes"] == reads * 6 * h * f
    assert stats["weight_c2c_bytes"] == transfers
    assert stats["weight_residency_hits"] == hits
    if tokens == 32 and experts == 512:
        assert stats["group_tokens"] == ([11, 11, 10] if h == 2048 else [32])
        assert reads == 13
    if tokens == 3 and experts == 512:
        assert stats["group_tokens"] == [2, 1]
    if tokens > 1:
        assert stats["expert_groups"] < tokens and hits > 0
    assignments = rows(work / "assignments.csv")
    expected_rows = []
    for task in rows(work / "tasks.csv"):
        for i in range(int(task["valid_rows"])):
            record = assignments[int(task["assignment_base"]) + i]
            expected_rows.append(expected[int(record["expert"])][int(record["token"])])
    expected = np.stack(expected_rows)
    bits = np.fromfile(work / "expert_swiglu.bf16", dtype="<u2")
    actual = (bits.astype("<u4") << 16).view("<f4").reshape(-1, f)
    np.testing.assert_allclose(actual, expected, rtol=0.01, atol=1e-6)


def trace_coverage(events, begin, end):
    # Adjacent launches may compact differently at the cut. Compare physical
    # coverage after expanding both repeat dimensions.
    result = Counter()
    for row in events:
        for i in range(int(row["inner_count"])):
            for j in range(int(row["outer_count"])):
                offset = i * int(row["inner_interval"]) + j * int(row["outer_interval"])
                lo, hi = int(row["start"]) + offset, int(row["end"]) + offset
                detail = row["detail"].split(" issues=")[0]
                for cycle in range(max(begin, lo), min(end, hi)):
                    result[cycle, row["resource"], detail] += 1
    return result


def check_trace(args, work, bank, activation, baseline):
    out = work / "trace"
    command = [args.runner, work / "moe.ftlpu", bank, out, "--session", activation]
    subprocess.run(command + ["--trace-mode", "full"], check=True)
    events = rows(out / "pipeline.csv")
    resources = {r["resource"] for r in events}
    assert {"VXM.Command", "VXM.Configure", "VXM.Execute", "Session.Invocation"} <= resources
    # Router and expert joins are routing completion events. This fixture
    # has no pageable weights; treating either join as DDR inflates net use.
    assert "ICU.RoutingWait" in resources and "ICU.PageReadyWait" not in resources
    assert any(name.startswith("VXM.C") and name[5:].isdigit() for name in resources)
    for side in ("E0", "W0"):
        for queue in ("Compute", "Load", "Dequant"):
            assert f"MXM.{side}.{queue}" in resources, (side, queue, sorted(resources))
    # The static router and RCU-owned expert share one post-edge sampler.
    launches = [r for r in events if r["resource"].startswith("MXM.") and
                r["resource"].rsplit(".", 1)[-1] in ("Compute", "Load", "Dequant")]
    assert launches and all("stage=launch evidence=observed" in r["detail"] for r in launches)
    tasks = rows(out / "tasks.csv")
    assert [(r["start"], r["end"]) for r in events if r["resource"] == "MoE.Task"] == [
        (r["begin"], r["end"]) for r in tasks]
    # Instruction detail is opt-in. Check actual launches, not the number
    # of rows in the CSV or the width of multi-cycle SXM events.
    detailed = work / "trace-detailed"
    subprocess.run([*command[:3], detailed, *command[4:], "--trace-mode", "full",
                    "--trace-detail", "instructions"], check=True)
    detail_rows = rows(detailed / "pipeline.csv")
    # CModel exposes four launch pulses. Backend timing comes from the
    # decoded program and is available only with instruction detail.
    backend = [row for row in detail_rows if row["resource"].endswith(".Backend")]
    assert {row["resource"] for row in backend} >= {"MXM.E0.Backend", "MXM.W0.Backend"}
    assert all("stage=scheduled evidence=program" in row["detail"] for row in backend)
    assert "issue_data" not in events[0] and "issue_data" in detail_rows[0]
    def decoded(row):
        if not row["issue_data"]:
            return []
        data = row["issue_data"].split("|")
        assert len(data) == int(row["detail"].split(" issues=")[-1])
        return [dict(field.split("=", 1) for field in issue.split()) for issue in data]
    records = [(r["resource"], rec) for r in detail_rows for rec in decoded(r)]
    assert any(name == "MEM.E.Read" and int(r["addr"]) >= 0 and "delay3" in r
               and "word" in r for name, r in records)
    assert any(name.endswith(".Transpose") and "src" in r and "packet" in r
               for name, r in records)
    assert any(name == "VXM.Command" and r.get("chain") == "8" and "alu0" in r
               for name, r in records)
    assert any(name == "MXM.E0.Backend" and r.get("op") == "DirectOut"
               for name, r in records)
    assert all(r.get("params") != "unmatched" for name, r in records
               if name == "VXM.Command" or name.endswith(".Backend"))
    for name in ("cycles.json", "output.bf16", "expert_swiglu.bf16", "tasks.csv"):
        assert (detailed / name).read_bytes() == (out / name).read_bytes()
    # Sidecar generation must not change the executable. All task launches,
    # including coalesced Dequant beats, must match template-relative edges.
    mapped = work / "mapped.ftlpu"
    subprocess.run([args.compile, "--input-stage", "kernel", "--input", work / "moe.mlir",
                    "--target-config", args.target_config, "--output", mapped,
                    "--emit-operator-map"], check=True)
    assert mapped.read_bytes() == (work / "moe.ftlpu").read_bytes()
    mapping = json.loads((work / "mapped.ftlpu.operators.json").read_text())
    assert mapping["schema"] == "ftlpu.operator-map.v3"
    ops = {op["operator_id"]: op for op in mapping["operators"]}
    instructions = mapping["runs"] + mapping["bindings"]
    assert len({r["instruction_id"] for r in instructions}) == len(instructions)
    assert all(r["operator_id"] in ops for r in instructions)
    for edge in mapping["dependencies"]:
        a, b = ops[edge["producer_id"]], ops[edge["consumer_id"]]
        if edge["type"] == "RAW":
            assert edge["tensor_id"] in a["output_tensors"]
            assert edge["tensor_id"] in b["input_tensors"]
    assert {"gate", "up", "activation", "expert_output"} <= {e["role"] for e in mapping["dependencies"]}
    instances = json.loads((detailed / "instances.json").read_text())
    assert instances["schema"] == "ftlpu.instances.v1"
    assert instances["program_id"] == mapping["program_id"]
    assert not (out / "instances.json").exists()
    assert len(instances["tasks"]) == len(tasks)
    for instance in instances["tasks"]:
        assert instance["valid_rows"] == len(instance["tokens"].split("|"))
        assert instance["weight_base"] == 64
    # A merged window must select a compiled alternative. Runtime must
    # never generate new task maps or programs from the winning IDs.
    assert instances["templates"] == []
    templates = [int(r["detail"].split(" template_block=")[1].split()[0])
                 for r in events if r["resource"] == "MoE.Task"]
    assert len(templates) == len(tasks) and max(templates) > 0
    weights = [b for b in mapping["bindings"] if b["scope"] == "task" and b["role"] == "weight"]
    assert {"Gate", "Up", "Down"} <= {b["op"] for b in weights}
    assert all(b["weight_bank"] and b["extent"][2] > 0 for b in weights)
    for task, block in zip(tasks, templates):
        runs = [r for r in mapping["runs"] if r["scope"] == "task" and r["block"] == block]
        assert {r["op"] for r in runs} == {"Gate", "Up", "SwiGLU", "Down"}
        lanes = {r["resource"] for r in runs}
        begin, end = int(task["begin"]), int(task["end"])
        actual = Counter()
        for (cycle, lane, _), count in trace_coverage(detail_rows, begin, end).items():
            if lane in lanes:
                actual[cycle - begin, lane] += count
        expected = Counter()
        for r in runs:
            repeats = int(task["valid_rows"]) if r["per_token"] else 1
            for i in range(r["count"] * repeats):
                expected[r["start"] + i * r["interval"], r["resource"]] += 1
        assert actual == expected, ((actual - expected).most_common(5), (expected - actual).most_common(5))
    spans = [r for r in events if r["resource"] in ("MoE.Router", "MoE.Page")]
    invocation, = [r for r in events if r["resource"] == "Session.Invocation"]
    assert spans[0]["start"] == invocation["start"] and spans[-1]["end"] == invocation["end"]
    assert all(a["end"] == b["start"] for a, b in zip(spans, spans[1:]))
    # Check full-run accounting without hardcoding the current device latencies.
    analyzer = Path(__file__).resolve().parents[2] / "tools/pipeline_viewer/analyze_pipeline.py"
    subprocess.run([sys.executable, analyzer, out / "pipeline.csv"], check=True, stdout=subprocess.DEVNULL)
    report = json.loads((out / "analysis/summary.json").read_text())
    totals, g = report["totals"], report["geometry"]
    per_launch = g["rows"] * g["columns"] * g["terms"] * g["outputs"]
    for unit in ("MXM.E0", "MXM.W0"):
        assert totals[unit + ".macs"] == totals[unit + ".Compute"] * per_launch
        assert sum(report["gap_cycles"][unit].values()) + totals[unit + ".mac_active"] == totals["sampled"]
    assert 0 < totals["vxm_all_tiles_wait"] <= totals["vxm_input_wait"] <= totals["vxm_busy"]
    assert len(rows(out / "analysis/handoffs.csv")) >= len(tasks)
    # Cut through a wave and end on a command whose SL0 configuration
    # falls outside the window.
    begin = min(int(r["start"]) for r in events if r["resource"] == "MXM.E0.MAC"
                and int(r["start"]) >= int(tasks[0]["begin"])) + 2
    end = min(int(r["start"]) for r in events if r["resource"] == "VXM.Command"
              and int(r["start"]) >= begin) + 1
    cut = work / "window"
    subprocess.run([*command[:3], cut, *command[4:], "--trace-mode", "window",
                    "--trace-cycle-begin", str(begin), "--trace-cycle-end", str(end)], check=True)
    window = rows(cut / "pipeline.csv")
    assert trace_coverage(window, 0, 2**63) == trace_coverage(events, begin, end)
    for name in ("cycles.json", "output.bf16", "expert_swiglu.bf16", "tasks.csv"):
        assert (out / name).read_bytes() == (baseline / name).read_bytes() == (cut / name).read_bytes()


def check_session(args, work, tokens, h):
    # A ModelSession must consume the live activation binding. Poison the
    # copy in a small test operand so falling back to file X is observable.
    bank = work / "operands.bf16"
    activation = work / "hidden.bf16"
    with bank.open("rb") as stream:
        activation.write_bytes(stream.read(tokens * h * 2))
    if h == 32:
        bank = work / "session-bank.bf16"
        bank.write_bytes(bytes(tokens * h * 2) + (work / "operands.bf16").read_bytes()[tokens * h * 2:])
    out = work / "session"
    subprocess.run([args.runner, work / "moe.ftlpu", bank, out, "--session", activation], check=True)
    if tokens == 2 and h == 32:
        assert not (out / "pipeline.csv").exists()
        check_trace(args, work, bank, activation, out)
    assert (work / "output.bf16").read_bytes() == (out / "output.bf16").read_bytes()
    direct = json.loads((work / "cycles.json").read_text())
    session = json.loads((out / "cycles.json").read_text())
    for key in ("expert_groups", "expert_operand_bytes", "weight_c2c_bytes", "weight_residency_hits"):
        assert session[key] == direct[key], (key, session, direct)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--target-config", required=True)
    parser.add_argument("--full-qwen", type=Path, help="run a full-size Qwen3-Next decode MoE in this directory")
    parser.add_argument("--full-prefill", type=Path, help="run a full-size 32-token Qwen3-Next MoE")
    args = parser.parse_args()
    if args.full_prefill:
        args.full_prefill.mkdir(parents=True, exist_ok=False)
        run_grouped(args, args.full_prefill, 512, 10, 2048, 512, 32, session=True)
        return
    if args.full_qwen:
        args.full_qwen.mkdir(parents=True, exist_ok=False)
        run_grouped(args, args.full_qwen, 512, 10, 2048, 512, 1)
        return
    with tempfile.TemporaryDirectory() as tmp:
        run_grouped(args, Path(tmp), 65, 2, 32, 32, 2)
        check_session(args, Path(tmp), 2, 32)
        # Each alternative must own its own complete K chain. In particular,
        # different alternatives can start at the same scratch DDR address.
        run_grouped(args, Path(tmp), 65, 2, 32, 288, 2)
        assert json.loads((Path(tmp) / "cycles.json").read_text())["group_pages"] == [2]
        # Exercise the full router and compact table with a cheap FFN.
        run_grouped(args, Path(tmp), 512, 10, 32, 32, 3)
        check_session(args, Path(tmp), 3, 32)
        # More tasks than the cmodel's bounded trace can hold.
        run_grouped(args, Path(tmp), 512, 10, 32, 32, 32)
        result = compile_case(args, Path(tmp), 512, 512, 2048, 32, 10)
        assert result.returncode == 0, result.stderr
        # Only the local PLAN adds a shared slot. Global SELECT can
        # address the last RCU expert, but K must leave one slot free.
        assert compile_case(args, Path(tmp), 32, 1024, 32, 1, 15).returncode == 0
        for experts, k in ((1025, 10), (512, 16)):
            result = compile_case(args, Path(tmp), 32, experts, 32, 1, k)
            assert result.returncode and "RCU capacity" in result.stderr
    # Single panel, multi-panel, >4 KiB, then full page + one-panel tail.
    for intermediate in (32, 96, 160, 288):
        run_case(args, intermediate)
    # Route using the last K panel. Check multi-row reductions, then
    # continuation pages and a single-row stripe with compact MXM repeats.
    run_case(args, 64, h=96)
    run_case(args, 288, h=64, tokens=1)
    run_case(args, 32, h=576, tokens=1)
    with tempfile.TemporaryDirectory() as tmp:
        result = compile_case(args, Path(tmp), 32, h=48)
        assert result.returncode and "full 32-column panels" in result.stderr
        result = compile_case(args, Path(tmp), 48)
        assert result.returncode and "full 32-column panels" in result.stderr
        # Full continuation page plus a third launch with a short tail.
        result = compile_case(args, Path(tmp), 544)
        assert result.returncode == 0, result.stderr
        binary = Path(tmp) / "moe.ftlpu"
        data = binary.read_bytes()
        assert data.count(b"NMX2") == 9
        # These are valid v43 leaves individually, but reordering the first
        # two would read stale partials and swap the Gate/Down offsets.
        first = data.index(data[:8], 12) - 4
        second = first + 4 + int.from_bytes(data[first:first + 4], "little")
        tail = second + 4 + int.from_bytes(data[second:second + 4], "little")
        binary.write_bytes(data[:first] + data[second:tail] + data[first:second] + data[tail:])
        bad = subprocess.run([args.runner, binary, Path(tmp) / "operands.bf16", tmp],
                             capture_output=True, text=True)
        assert bad.returncode and "disjoint and ordered" in bad.stderr, bad.stderr
        # The full weight table leaves fewer than eight panels of RCU RAM.
        result = compile_case(args, Path(tmp), 256, experts=24)
        assert result.returncode == 0, result.stderr
        assert binary.read_bytes().count(b"NMX2") > 3


def compile_case(args, work, intermediate, experts=4, h=32, tokens=5, k=2):
    source = work / "moe.mlir"
    source.write_text(kernel(intermediate, experts, h, tokens, k), encoding="utf-8")
    return subprocess.run([args.compile, "--input-stage", "kernel", "--input", source,
                           "--target-config", args.target_config, "--output", work / "moe.ftlpu"],
                          capture_output=True, text=True)


def run_case(args, intermediate, h=32, tokens=5):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        hidden = fixture(work, intermediate, h, tokens)
        result = compile_case(args, work, intermediate, h=h, tokens=tokens)
        assert result.returncode == 0, result.stderr
        binary = work / "moe.ftlpu"
        # Router, East Gate/Up and West Down must all be native images.
        program = binary.read_bytes()
        pages = program.count(b"NVX1")
        assert pages >= (intermediate + 255) // 256
        if h == 32:
            assert pages == (intermediate + 255) // 256
        assert program.count(b"NMX2") == 3 * pages and program.count(b"NVX1") == pages
        subprocess.run([args.runner, binary, work / "operands.bf16", work], check=True)
        compare(work / "reference.npz", work)
        tasks = rows(work / "tasks.csv")
        assert {int(t["valid_rows"]) for t in tasks} == ({1, 2} if tokens > 1 and h <= 512 else {1})
        assignments = rows(work / "assignments.csv")
        stats = json.loads((work / "cycles.json").read_text())
        active = len({t["expert"] for t in tasks})
        assert stats["weight_pages"] == pages
        if pages > 1:
            events = rows(work / "pipeline.csv")
            spans = [r for r in events if r["resource"] == "MoE.Page"]
            launches = [r for r in events if r["resource"] == "MoE.Task"]
            assert len(spans) == pages and len(launches) == pages * len(tasks)
            # An expert has exactly one activation/cast pair per panel,
            # even for a partial task. Each command must use valid_rows,
            # not process unused rows of the maximum scratch allocation.
            selected_events = [e for e in events if e["resource"] in ("VXM.Command", "VXM.C0")]
            for launch in launches:
                details = dict(token.split("=", 1) for token in launch["detail"].split() if "=" in token)
                panels = int(details["columns"]) // 32
                coverage = trace_coverage(selected_events, int(launch["start"]), int(launch["end"]))
                counts = Counter()
                for (_, unit, _), repeats in coverage.items():
                    counts[unit] += repeats
                assert counts["VXM.Command"] == panels * 2, (launch, counts)
                assert counts["VXM.C0"] == panels * int(details["valid_rows"]), (launch, counts)
            for i, span in enumerate(spans):
                selected = [r for r in launches if f" page={i} " in r["detail"]]
                assert len(selected) == len(tasks)
                assert all(int(span["start"]) <= int(r["start"]) < int(r["end"]) <= int(span["end"])
                           for r in selected)
        assert stats["weight_residency_hits"] == pages * (len(tasks) - active)
        # Six weight planes, four zero broadcasts per page and two BF16
        # byte planes for the identity that restores each previous partial.
        vectors = 6 * intermediate * (h // 32) + 4 * pages + 64 * (pages - 1)
        assert stats["weight_c2c_bytes"] == active * vectors * 32
        expected = []
        for task in tasks:
            for i in range(int(task["valid_rows"])):
                record = assignments[int(task["assignment_base"]) + i]
                expected.append(hidden[int(record["expert"]), int(record["token"])])
        bits = np.fromfile(work / "expert_swiglu.bf16", dtype="<u2")
        actual = (bits.astype("<u4") << 16).view("<f4").reshape(-1, intermediate)
        np.testing.assert_allclose(actual, expected, rtol=0.01, atol=1e-6)


if __name__ == "__main__":
    main()
