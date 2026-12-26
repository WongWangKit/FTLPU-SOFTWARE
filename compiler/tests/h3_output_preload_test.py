"""Exercise the MAX output projection / QK and PV dual buffers on a real export.

python -B compiler/tests/h3_output_preload_test.py PATH_TO_STATIC_EXPORT [--require-narrow]
"""
import argparse
import re
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import h3_qk_static_trace as audit
from h3_qk_static_trace import (direct_mem_issue, head_operands, matrix_trains, narrow_direct_overlap, narrow_opening,
                                graph_plan, page_windows, physical_trains,
                                projection_pages, rows, text_file, verify_output_preload)


def check_deferred_contexts(root, graph, windows):
    """Opt in by observed timing, never by a required number of late words."""
    trace = text_file(root/"decoder_layer.schedule.mlir")
    geometry = projection_pages(graph, windows)
    for hi, col in re.findall(r'end = (\d+) : i64, name = "joint\.b0\.output\.t0\.c(\d+)"', trace):
        k = int(col)//320
        page = next(i for i, (family, _, offset, width, _, _) in enumerate(geometry)
                    if family == "out" and offset <= k < offset+width)
        if (int(hi) > audit.guard_cut(windows[page]) and page+1 < len(windows)
                and windows[page][:2] == windows[page+1][:2]):
            break
    else:
        if audit.page_guard() == 1:
            audit.audit_shared_pages(root, root/"icu", windows)
        return
    icu = root/"icu"
    guards = audit.audit_shared_pages(root, icu, windows)
    limit = 1+int(re.search(r"# max_cycle=(\d+)", (icu/"sxm_transpose_E.icu.csv").read_text())[1])
    data = dict(stats=dict(shared_page_guards=guards, cycles=limit), tracks={"分页保护": windows})
    with patch.object(audit, "verify_late_context_words", wraps=audit.verify_late_context_words) as entry:
        audit.verify_output_retirement(data, root, icu, require_carry=False)
    args = entry.call_args.args
    graph, _, _, spans, fetches, queues, _ = args
    homes = {h["name"]: h for h in graph["memory_resource_allocations"]}
    nodes = {n["name"]: n for n in graph["nodes"]}
    before = data["stats"]["deferred_context_words"]
    if not before:
        raise AssertionError("late context not audited")

    def reject(change, reason):
        with change:
            try:
                audit.verify_late_context_words(*args)
            except ValueError as error:
                if reason not in str(error):
                    raise
            else:
                raise AssertionError("accepted invalid late context: "+reason)

    with patch.object(audit, "head_operands", return_value=head_operands(icu)):
        for proof in before:
            k, hi = proof["word"], proof["end"]
            n = nodes[f"joint.b0.output.t0.c{k*320}"]
            home = homes[f"graph.{n['node']}:0"]
            reject(patch.dict(spans, {k: (proof["start"], hi-1)}), "context FIFO timing")
            reject(patch.dict(n, source_runs=n["source_runs"]+1), "context runs")
            reject(patch.dict(home, base_row=home["base_row"]+1), "FIFO return")
            head = min(55, (k*320+319)//128)
            pv = nodes[f"joint.b0.h{head}.q0.pv"]
            source = homes[f"graph.{pv['node']}:0"]
            reject(patch.dict(source, base_row=source["base_row"]+1), "deferred PV read")
            for side, byte in fetches[k]:
                reject(patch.dict(fetches[k], {(side, byte): hi+39}), "before first activation")
            key = ("W", home["slices"][0], home["banks"][0])
            other = (hi-42, hi-41, "MEM_READ_MACRO", "E30", home["base_row"], 1, 1)
            reject(patch.dict(queues, {key: queues[key]+[other]}), "MEM queue collision")
            extra = (hi, hi+1, "MEM_READ_MACRO", "E14", home["base_row"]+319, 1, 1)
            reject(patch.dict(queues, {key: queues[key]+[extra]}), "early deferred activation")
        if audit.verify_late_context_words(*args) != before:
            raise AssertionError("context tests altered the original proof")
    print(f"{len(before)} deferred words, {10*len(before)} invalid contexts rejected")


def check_direct_buffers(root, graph, windows):
    """Mutate a real launch while keeping its graph and all other trains fixed."""
    program = list(rows(root / "icu" / "native_mxm_runs.csv"))
    geometry = projection_pages(graph, windows)
    physical = list(matrix_trains(program, windows, geometry))
    dequant = {(int(r["unit"]), r["start"]): r for r in program if r["stream"] == "dequant"}
    seen, previous = set(), {}
    overlaps = rejected = 0

    def reject(changes, diagnostic=None):
        nonlocal rejected
        with ExitStack() as stack:
            for op, fields in changes:
                stack.enter_context(patch.dict(op, fields))
            try:
                list(matrix_trains(program, windows, geometry))
            except ValueError as exc:
                if diagnostic and diagnostic != str(exc):
                    raise
                rejected += 1
                return
            raise AssertionError("accepted invalid DirectOut buffer or issue")

    for unit, _, ld, cp, be in physical:
        prior = previous.get(unit)
        previous[unit] = cp, be
        if be["backend_op"] != "DirectOut":
            continue
        bank = int(ld["effective_weight_buffer"])
        if bank not in seen:
            seen.add(bank)
            dq = dequant[unit, ld["start"]]
            for op, key, wrong in ((ld, "command_word", int(ld["command_word"]) ^ 2),
                                   (cp, "command_word", int(cp["command_word"]) ^ 1),
                                   (cp, "command_word", int(cp["command_word"]) ^ 4),
                                   (dq, "command_word", 7), (cp, "task_weight_buffer", 1)):
                reject([(op, {key: str(wrong)})])
            start = int(ld["start"])+321
            reject([(cp, {"start": str(start)}), (be, {"start": str(start+87)})])
        if (not prior or prior[1]["backend_op"] != "DirectOut" or
                int(ld["start"]) >= int(prior[0]["start"])+int(prior[0]["count"])):
            continue
        overlaps += 1
        # Keep Load and Compute consistent. Only the live weight array
        # collision, not an inconsistent word, must reject this choice.
        other = bank ^ 1
        reject([(ld, {"effective_weight_buffer": str(other), "command_word": str(2*other)}),
                (cp, {"effective_weight_buffer": str(other),
                      "command_word": str(int(cp["command_word"]) ^ 1)})],
               "next load overwrites active weight buffer")
    print(f"DirectOut banks {sorted(seen)}, {overlaps} overlapping raw loads, "
          f"{rejected} invalid raw commands rejected")


def check_narrow_slots(graph, windows, programs, required):
    geometry = projection_pages(graph, windows)
    if not narrow_opening(geometry):
        if required:
            raise AssertionError("missing mixed-width output opening")
        return
    page = len(geometry)-7
    direct = [(u, ld, cp, be) for u, p, ld, cp, be in programs
              if u and p == page and be["backend_op"] == "DirectOut"]

    def verify():
        return narrow_direct_overlap(programs, graph, windows, page, direct)

    proof = verify()
    slots = sum(x["simultaneous_e0_compute"] for x in proof)
    if required and not slots:
        raise AssertionError("missing simultaneous narrow E0 and DirectOut Compute")
    rejected = 0
    for u in sorted({row[0] for row in direct}):
        _, load, compute, backend = next(row for row in direct if row[0] == u)
        _, _, fresh, _, first = next(x for x in programs if x[0] == u and x[1] == page+1)
        for op, key, wrong in (
                (load, "start", str(windows[page][1]-1)),
                (compute, "start", str(int(load["start"])+321)),
                (backend, "command_word", str(int(backend["command_word"]) ^ 8192)),
                (fresh, "start", str(windows[page+1][1])),
                (first, "acc_base_row", "320")):
            with patch.dict(op, {key: wrong}):
                try:
                    verify()
                except ValueError:
                    rejected += 1
                else:
                    raise AssertionError("unsafe direct issue on narrow opening")
    # Moving the trailing sibling one beat into the preceding load must
    # fail even though its compute is still late enough and has a home.
    west = sorted((int(ld["start"]), u, ld) for u, ld, _, _ in direct if u >= 2)
    for (start, u, _), (at, v, trailing) in zip(west, west[1:]):
        if u == v:
            continue
        name, = (x["name"] for x in proof if x["unit"] == v and x["load"] == at)
        node, = (n for n in graph["nodes"] if n["name"] == name)
        with patch.dict(trailing, start=str(start+319)), patch.dict(node, start=start+319):
            try:
                verify()
            except ValueError as err:
                if "shared SR6/7 collision" not in str(err):
                    raise
                rejected += 1
            else:
                raise AssertionError("two western units consumed the same raw weight port")
    if verify() != proof:
        raise AssertionError("narrow issue test changed its input")
    print(f"{len(proof)} spare-unit jobs, {slots} "
          f"Compute slots alongside E0, {rejected} unsafe issues rejected")


def check(root, require_narrow=False):
    graph = graph_plan(root)
    windows = page_windows(text_file(root / "decoder_layer.schedule.mlir"))
    check_deferred_contexts(root, graph, windows)
    # patch.dict uses update. A Counter would add the injected zero to
    # the old value and the missing-plane case would test an intact image.
    issued = dict(head_operands(root/"icu")[3])
    check_direct_buffers(root, graph, windows)
    # Avoid editing the memoized physical_trains result, even on exceptions.
    programs = [(u, p, dict(ld), dict(c), dict(b))
                for u, p, ld, c, b in physical_trains(root / "icu", windows)]
    check_narrow_slots(graph, windows, programs, require_narrow)
    checked = overlaps = rejected = 0
    for unit in sorted({entry[0] for entry in programs}):
        local = [row for row in programs if row[0] == unit]
        for prior, current, following in zip(local, local[1:], local[2:]):
            _, page, ld, cp, be = current
            _, prev_page, old, tail, store = prior
            if (prev_page != page or store["backend_op"] != "AccStore" or
                    be["backend_op"] != "DirectOut" or
                    int(ld["start"]) >= int(store["start"]) + int(store["count"]) + 40):
                continue
            limit = audit.guard_cut(windows[page + 1])

            def validate(end=limit):
                return verify_output_preload(unit, page, (ld, cp, be), programs, windows, end, graph, issued)

            proof = validate()
            checked += 1
            if proof["head"].endswith(".qk0"):
                node, = (n for n in graph["nodes"] if n["name"] == proof["head"])
                home, = (n for n in graph["memory_resource_allocations"]
                         if n["name"] == f"graph.{node['node']}:0")
                commands = []
                for byte, sl in enumerate(home["slices"]):
                    key = ("E", sl, home["banks"][0])
                    when = direct_mem_issue(int(be["start"]), "E" if unit < 2 else "W", sl)
                    sr = ("W" if unit < 2 else "E")+str(int(be["result_stream"])%32+byte)
                    command = (key, "MEM_WRITE_MACRO", sr, when, home["base_row"], 320, 1)
                    commands.append((command, "FP32 score write"))
                head = node["name"].split(".")[2]
                for operand, launch, port, step in (("q", ld, 6, -1), ("k", cp, 24+2*(unit%2), 1)):
                    name = f"{operand}_mm_rope.t0.{head}.token_major"
                    producer, = (n for n in graph["nodes"] if n["name"] == name)
                    origin, = (n for n in graph["memory_resource_allocations"]
                               if n["name"] == f"graph.{producer['node']}:0")
                    for byte, sl in enumerate(origin["slices"]):
                        key = ("EW"[unit//2], sl, origin["banks"][0])
                        when = int(launch["start"])-12+sl//4
                        address = origin["base_row"] + (319 if step == -1 else 0)
                        command = (key, "MEM_READ_MACRO", f"E{port+byte}", when, address, 320, step)
                        commands.append((command, "BF16 operand"))
                for command, diagnostic in commands:
                    if issued.get(command) != 1:
                        raise AssertionError("missing QK operand or score byte in the original export")
                    with patch.dict(issued, {command: 0}):
                        try:
                            validate()
                        except ValueError as e:
                            if diagnostic not in str(e):
                                raise
                            rejected += 1
                        else:
                            raise AssertionError("missing score or operand plane accepted")
                ready = max(key[3] for key, _ in commands[:4])+320+20
                with patch.dict(node, end=ready-1):
                    try:
                        validate()
                    except ValueError as e:
                        if "premature readiness" not in str(e):
                            raise
                        rejected += 1
                    else:
                        raise AssertionError("score ready before its final SL write")
            if not proof["overlap"]:
                continue
            overlaps += 1
            _, reload_page, reload_op, _, reload_be = next(
                row for row in local if row[1] > page and row[-1]["backend_op"] != "DirectOut")
            # Check the first forbidden beat even when two weight bindings
            # share the reload stop. The two bindings still have distinct IDs.
            next_guard = next(audit.guard_cut(window) for window in windows[reload_page+1:]
                              if window[1] > windows[reload_page][1])
            peer = next(l for u, p, l, _, b in programs if u == (unit ^ 1)
                        and b["backend_op"] == "DirectOut")
            cases = (
                (ld, "effective_weight_buffer", old["effective_weight_buffer"]),
                (ld, "start", str(int(tail["start"]) - 1)),
                (tail, "count", "319"),
                (be, "start", str(int(be["start"]) - 1)),
                (cp, "start", str(int(tail["start"]) + int(tail["count"]) - 1)),
                (cp, "activation_stream", "30"),
                (be, "command_word", str(int(be["command_word"]) ^ 8192)),
                (peer, "start", str(int(ld["start"]) + 319)),
                (reload_op, "effective_weight_buffer", old["effective_weight_buffer"]),
                (reload_op, "start", str(windows[reload_page][1])),
                (reload_be, "start", str(next_guard + 1 - int(reload_be["count"]))),
            )
            if following[4]["backend_op"] == "DirectOut":
                cases += ((following[2], "start", str(int(ld["start"])+319)),
                          (following[3], "command_word", str(int(following[3]["command_word"]) ^ 1)),
                          (following[4], "command_word", str(int(following[4]["command_word"]) ^ 8192)))
            for op, field, bad in cases:
                if op[field] == bad:
                    raise AssertionError(("unchanged negative case", unit, page, field))
                with patch.dict(op, {field: bad}):
                    try:
                        validate()
                    except ValueError:
                        rejected += 1
                    else:
                        raise AssertionError(("invalid preload admitted", unit, page, field))
            try:
                validate(int(be["start"]) + int(be["count"]) + 39)
            except ValueError:
                rejected += 1
            else:
                raise AssertionError("accepted a truncated PV drain")
            if validate() != proof:
                raise AssertionError("negative test changed an input")
    if not overlaps:
        raise AssertionError("missing actual overlap between W8 Compute and PV Load")
    print(f"{checked} early loads, {overlaps} concurrent with W8 Compute, "
          f"{rejected} invalid preloads rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-narrow", action="store_true")
    parser.add_argument("--page-hold", action="store_true")
    opts = parser.parse_args()
    check(opts.root, opts.require_narrow)
