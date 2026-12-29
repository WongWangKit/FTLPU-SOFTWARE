"""Verify bound W8 page admission using a real H3 static export.

python -B compiler/tests/h3_shared_page_test.py PATH_TO_STATIC_EXPORT [--require-triple]
python -B compiler/tests/h3_shared_page_test.py PATH_TO_STATIC_EXPORT --page-hold --require-qkv-pattern 2+1
"""
import argparse
import re
import struct
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import h3_qk_static_trace as audit


def check(root, require_triple=False, require_opening=False, require_qkv_pattern=None,
          require_output_split=False, require_first_close=False, require_opening_split=False):
    if require_opening_split and (require_opening or require_first_close):
        raise ValueError("independent opening conflicts with a required opening rendezvous")
    icu = root / "icu"
    schedule = root / "decoder_layer.schedule.mlir"
    text = audit.text_file(schedule)
    windows = audit.page_windows(text)
    graph = audit.graph_plan(root)
    geometry = audit.projection_pages(graph, windows)
    if audit.page_guard() == 1:
        import h3_page_hold as hold
        with patch.object(hold, "verify_weight_epoch", wraps=hold.verify_weight_epoch) as weight_audit:
            proof = audit.audit_shared_pages(root, icu, windows)
        epochs_checked = [call.args for call in weight_audit.call_args_list]
        if len(epochs_checked) != len(windows):
            raise AssertionError("incomplete W8 stop evidence")
    else:
        proof = audit.audit_shared_pages(root, icu, windows)
    patterns = audit.qkv_page_patterns(windows, geometry)
    if require_qkv_pattern and (require_qkv_pattern not in patterns or sum(patterns.values()) != 18):
        raise AssertionError(f"missing required Q/K/V page pattern {require_qkv_pattern} in {patterns}")
    groups = [group for _, group in audit.shared_groups(windows, geometry)]
    triples = [group for group in groups if len(group) == 3]
    if ((not proof and not (audit.page_guard() == 1 and require_qkv_pattern == "1+1+1"))
            or (require_triple and not triples)):
        raise AssertionError("required shared pages missing")
    openings = [p for p in proof if "opening_regions" in p]
    if require_opening and len(openings) != 1:
        raise AssertionError("missing shared output opening")
    # In this physical K-major order the last full/tail close and the
    # standalone band's K0/K1 may each replace an all-of with a new stop.
    closing_cuts = []
    if audit.narrow_opening(geometry):
        for i, (left, right) in enumerate(zip(geometry, geometry[1:]), 1):
            if (left[0] == right[0] == "out" and right[2:4] == (12, 11)
                    and (left[1] == right[1] or (left[2:5] == (12, 11, 4) and right[4] == 1))
                    and windows[i-1][1] != windows[i][1]):
                closing_cuts.append(i)
    if require_output_split and (audit.page_guard() != 1 or len(closing_cuts) != 2
                                 or any(i in group or i-1 in group for i in closing_cuts for group in groups)):
        raise AssertionError("missing independent output closing stops")
    def check_first_close(candidate):
        # The opening order proves that the first two full closing pages
        # belong to different N stripes. Keep the opening rendezvous and
        # require two independent, nonempty closing epochs.
        if audit.page_guard() != 1 or not audit.narrow_opening(geometry):
            raise ValueError("expected PAGE_HOLD narrow opening")
        opening = next(i for i, page in enumerate(geometry) if page[0] == "out")
        close = next(i for i, page in enumerate(geometry) if page[0] == "out" and page[2])
        if (candidate[opening][:2] != candidate[opening+1][:2] or
                any(candidate[i][1] >= candidate[i+1][0] for i in range(close-1, close+2))):
            raise ValueError("missing independent first closing stops")
        return close

    rejected = 0

    def reject(run, error):
        nonlocal rejected
        try:
            run()
        except ValueError as exc:
            if error not in str(exc):
                raise
            rejected += 1
            return
        raise AssertionError("invalid shared page accepted")

    if require_first_close:
        close = check_first_close(windows)
        p = deepcopy(windows)
        p[close+1][:2] = p[close][:2]
        reject(lambda: check_first_close(p), "missing independent first closing stops")

    split_right = None
    if require_opening_split:
        if audit.page_guard() != 1 or not audit.narrow_opening(geometry):
            raise ValueError("expected PAGE_HOLD narrow opening")
        left = next(i for i, page in enumerate(geometry) if page[0] == "out")
        split_right = left+1

        def check_split(candidate):
            # Both K0 stripes must own a nonempty epoch, including at the
            # QKV boundary. Never infer independence from binding IDs.
            if not left or any(candidate[i][1] >= candidate[i+1][0]
                               for i in range(left-1, split_right+1)):
                raise ValueError("missing independent output opening stops")
            a, b = geometry[left][-1], geometry[split_right][-1]
            if (a["bank"] == b["bank"] or a["slices"] != b["slices"] or
                    b["release_before_node"] > a["consumer_node"] or
                    any(t["rows"] != 960 or t["base_row"] != 1024 or
                        t["last_consumer_node"] != t["consumer_node"] for t in (a, b))):
                raise ValueError("invalid independent opening lease")

        check_split(windows)
        merged = deepcopy(windows)
        merged[split_right][:2] = merged[left][:2]
        reject(lambda: check_split(merged), "missing independent output opening stops")
        with patch.dict(geometry[split_right][-1], bank=geometry[left][-1]["bank"]):
            reject(lambda: check_split(windows), "invalid independent opening lease")

        # Reconstruct the K0 wave from the NMX2 ICU queues. This checks
        # the actual Load/Compute/Backend trains, ACC ownership, any PV
        # preload, and that each independent region ends at the next cut.
        wave = [r for r in graph["physical_schedule"]["regions"]
                if r.get("role") == "output_accumulation_epoch"]
        issued = audit.head_operands(icu, read=audit.operand_rows(icu, graph, audit.rows))[3]
        trains = audit.physical_trains(icu, windows)

        def verify_wave():
            data = {"tracks": {"分页保护": windows}, "stats": {"shared_page_guards": proof}}
            audit.check_output_wave(data, root, icu, graph, geometry, wave, issued)

        with patch.object(audit, "physical_trains", return_value=trains):
            verify_wave()
            member = next(r for r in wave if r["node"] == geometry[left][-1]["consumer_node"])
            with patch.dict(member, end=member["end"]+1):
                reject(verify_wave, "incorrect grouped output page or activation boundary")
            backend = next(be for _, page, _, _, be in trains
                           if page == split_right and be["backend_op"] == "Store")
            with patch.dict(backend, acc_base_row="0"):
                reject(verify_wave, "incorrect grouped output accumulator")

    # Force the real guard layout onto a different K chain. Repeated
    # stops alone cannot establish a shared binding or a valid alias.
    p = deepcopy(windows)
    if windows[2][1] != windows[0][1]:
        for j in (1, 2):
            p[j][:2] = p[0][:2]
        reject(lambda: audit.audit_shared_pages(root, icu, p), "shared stops do not match")
    p[3][:2] = p[0][:2]
    reject(lambda: audit.page_epochs(p), "ambiguous shared page guard")
    # An edge-qualified build must not opt in a legacy task (or vice versa).
    # Exercise a complete group and one mixed binding independently.
    other = 99 if audit.page_guard() == 1 else 1
    with patch.object(audit, "page_guard", return_value=other):
        reject(lambda: audit.page_epochs(windows), "page guard")
    # The first two bindings may have independent stops. Exercise an
    # actual shared pair, or forge an inconsistent pair if none exists.
    j = groups[0][1] if groups else 1
    for width in (2 if audit.page_guard() == 1 else 98, other):
        p = deepcopy(windows)
        p[j][:2] = [p[j-1][1]-width, p[j-1][1]]
        reject(lambda: audit.page_epochs(p), "ambiguous shared page guard")
    if audit.page_guard() == 1:
        from h3_page_hold import verify_drain
        # Use the actual source image, never a short schedule alone.
        task = root/"task0.ftlpu"
        source = task.read_bytes()
        get = Path.read_bytes
        native = (icu/"NVX1_0.bin").read_bytes()
        cfg = 31+82*4
        raw = schedule.read_text(encoding="utf8")
        end, name, start = next((b, n.encode(), a) for b, n, a in re.findall(
            r'end = (\d+) : i64, name = "([^"]+)", start = (\d+) : i64', raw)
                                if not n.startswith("c2c.window."))
        label = source.index(struct.pack("<HHQQ", len(name), 0, int(start), int(end))+name)+20
        for pos, reason in ((cfg+8+9*4, "barrier protocol"),
                            (source.index(native)+12, "native compute images"),
                            (label, "timeline differs from task")):
            bad = bytearray(source)
            bad[pos] ^= 1
            with patch.object(Path, "read_bytes", lambda file: bytes(bad) if file == task else get(file)):
                reject(lambda: audit.audit_shared_pages(root, icu, windows), reason)
        # Preserve the actual all-of stop and corrupt only one page's
        # runtime-prefetch declaration in its source lease.
        name = f"c2c.window.binding:{windows[0][2].split()[1]}.page:0".encode()
        pos = source.index(name)-20
        n, floors = struct.unpack_from("<2I", source, cfg+8+4*4)
        for _ in range(n):
            pos += 20+struct.unpack_from("<H", source, pos)[0]
        bad = bytearray(source)
        bad[pos+10*floors+10] = 0
        with patch.object(Path, "read_bytes", lambda file: bytes(bad) if file == task else get(file)):
            reject(lambda: audit.audit_shared_pages(root, icu, windows), "runtime weight page use")
        epochs = audit.page_epochs(windows)
        stop = epochs[0][1]
        ready = min(m["cycle"] for m in epochs_checked[0][2])
        stops = [b for _, b, _ in epochs]
        next_stop = stops[stops.index(stop)+1]
        for kind in ("SXM", "NVX2"):
            verify_drain(ready+1, next_stop, stops, {stop: ready}, kind)
            reject(lambda: verify_drain(ready+1, next_stop+1, stops, {stop: ready}, kind), "crosses a frozen")
            reject(lambda: verify_drain(stops[0]-1, next_stop, stops, {stop: ready}, kind), "before common")
        # NVX2 needs common readiness. SXM instead needs all of its actual
        # input MEM instructions inside the new epoch, including first hops.
        reject(lambda: verify_drain(ready, next_stop, stops, {stop: ready}, "NVX2"), "before common")
        verify_drain(ready, next_stop, stops, {stop: ready}, "SXM")

        # Probe both sides of every real K cut, including independent A|B|C
        # and the split full/tail closing. Forging the old O rendezvous
        # must fail even when the two banks would permit co-residence.
        # Moving the stop to the exact drain edge is legal. One cycle
        # earlier would leave the preceding MEM wave in flight.
        for i in range(1, len(windows)):
            if i in closing_cuts or i == split_right:
                merged = deepcopy(windows)
                merged[i][:2] = merged[i-1][:2]
                reject(lambda: audit.audit_shared_pages(root, icu, merged), "shared stops do not match")
            elif (geometry[i][0] == "out" or geometry[i-1][:2] != geometry[i][:2]
                  or windows[i-1][1] == windows[i][1]):
                continue
            old, cut, before, end, shared = epochs_checked[i-1]
            now, later, after, tail, joined = epochs_checked[i]
            edge = end+hold.DELAY3_DRAIN
            if not edge <= cut == now == windows[i][1]:
                raise AssertionError("misassigned split page edge")
            hold.verify_weight_epoch(old, edge, before, end, shared)
            reject(lambda: hold.verify_weight_epoch(old, edge-1, before, end, shared), "crosses a frozen")
            with patch.dict(after[0], cycle=now-1):
                reject(lambda: hold.verify_weight_epoch(now, later, after, tail, joined),
                       "outside frozen epoch")
            if not joined:
                with patch.dict(after[-1], weight_ready_cycle=old):
                    reject(lambda: hold.verify_weight_epoch(now, later, after, tail, joined),
                           "invalid independent weight ready")

        # A later single-page stop cannot reuse an earlier ready marker,
        # even on a noninitial stripe that does not determine the minimum.
        joined = {i for group in groups for i in group}
        single = next((i for i in range(1, len(windows)) if i not in joined), None)
        if single is not None:
            binding = geometry[single][-1]["binding"]
            line = next(x for x in reversed(text.splitlines())
                        if f"address_binding = {binding} :" in x and "weight_page =" in x)
            wrong = f"weight_ready_cycle = {windows[single-1][1]} : i64"
            changed = (re.sub(r"weight_ready_cycle = \d+ : i64", wrong, line)
                       if "weight_ready_cycle =" in line else line.replace("weight_page =", wrong+", weight_page ="))
            mutated = text.replace(line, changed, 1)
            with patch.object(audit, "text_file", side_effect=lambda f: mutated if f == schedule else f.read_text(encoding="utf8")):
                reject(lambda: audit.audit_shared_pages(root, icu, windows), "invalid independent weight ready")

    for group in triples:
        _, j, k = group
        first, mid, last = (geometry[idx][-1] for idx in group)
        for where, changes in (
                (last, {"base_row": first["base_row"]+first["rows"]-1}),
                (last, {"bank": mid["bank"]}),
                (mid, {"bank": first["bank"]}),
                (last, {"release_before_node": first["consumer_node"]+1}),
                (last, {"rows": last["rows"]+1}),
                (mid, {"slices": [19]+mid["slices"][1:]})):
            with patch.dict(where, changes):
                reject(lambda: list(audit.shared_groups(windows, geometry)), "invalid three-page")
        wrong = list(geometry)
        wrong[j], wrong[k] = wrong[k], wrong[j]
        reject(lambda: list(audit.shared_groups(windows, wrong)), "invalid three-page")

    # Keep the all-of intact while corrupting the independent logical
    # regions and the first NMX2 issue after the overlapping boundary.
    for opening in openings:
        first, second = opening["bindings"]
        right = next(j for j, row in enumerate(geometry) if row[-1]["binding"] == second)
        regions = graph["physical_schedule"]["regions"]
        member, = [r for r in regions if r.get("role") == "output_accumulation_epoch"
                   and r["node"] == geometry[right][-1]["consumer_node"]]
        records = deepcopy(audit.physical_trains(icu, windows))

        def verify():
            return audit.verify_opening_pair(graph, text, icu, windows, geometry, right, opening["ready"])

        with patch.object(audit, "physical_trains", return_value=records):
            left, other = ([row for row in records if row[0] == 0 and row[1] == j]
                           for j in (right-1, right))
            if geometry[right-1][-1]["binding"] != first or verify() != opening["opening_regions"]:
                raise AssertionError("opening evidence changed")
            opening_member, = [r for r in regions if r.get("role") == "output_accumulation_epoch"
                               and r["node"] == geometry[right-1][-1]["consumer_node"]]
            for shift in (-1, 1):
                with patch.dict(opening_member, end=opening_member["end"]+shift):
                    reject(verify, "incorrect shared opening reservation")
            with patch.dict(member, start=windows[right][1]):
                reject(verify, "incorrect shared opening reservation")
            with patch.dict(other[0][2], effective_weight_buffer=left[-1][2]["effective_weight_buffer"]):
                reject(verify, "incorrect shared opening W8")
            with patch.dict(other[0][4], acc_base_row="0", command_word="1"):
                reject(verify, "incorrect shared opening W8")
            with patch.dict(other[0][3], start=str(int(left[-1][3]["start"])+320+87+39)):
                reject(verify, "insufficient shared opening WS separation")
            # A cut can retire both full K0 bands without a trailing PV.
            # In that case, corrupt the first K0 train into a premature
            # DirectOut and check that masking it as a PV is rejected.
            pv = next((r for r in records if r[1] == right and r[4]["backend_op"] == "DirectOut"), None)
            if pv is None:
                with patch.dict(other[0][4], backend_op="DirectOut"):
                    reject(verify, "invalid PV in shared opening")
            else:
                with patch.dict(pv[3], count="320"):
                    reject(verify, "invalid PV in shared opening")

    # Corrupt one binding at a time without changing any of the ICU tables.
    select = next((x for x in proof if len(x["bindings"]) == 3), proof[0] if proof else None)
    for binding in select["bindings"] if select else ():
        line = next(x for x in text.splitlines()
                    if f"address_binding = {binding} :" in x and "weight_ready_cycle =" in x)
        for attr, old, wrong, reason in (
                ("weight_ready_cycle", select["ready"], select["ready"]+1, "invalid shared weight ready"),
                ("address_binding", binding, binding+10000, "incorrect W8 binding")):
            changed = line.replace(f"{attr} = {old} :", f"{attr} = {wrong} :", 1)
            if line == changed:
                raise AssertionError("unchanged negative case")
            mutated = text.replace(line, changed, 1)
            with patch.object(audit, "text_file", side_effect=lambda f: mutated if f == schedule else f.read_text(encoding="utf8")):
                reject(lambda: audit.audit_shared_pages(root, icu, windows), reason)
    print(f"{len(proof)} shared guards, {len(triples)} triples, {rejected} invalid arrangements rejected, "
          f"Q/K/V {patterns}, {len(closing_cuts)} independent O cuts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-triple", action="store_true")
    parser.add_argument("--require-opening", action="store_true")
    parser.add_argument("--require-opening-split", action="store_true",
                        help="require independent PAGE_HOLD stops for both full K0 opening stripes")
    parser.add_argument("--require-first-close", action="store_true",
                        help="require the opening rendezvous and independent first closing pair")
    parser.add_argument("--require-output-split", action="store_true",
                        help="require both final output pairs to use independent PAGE_HOLD stops")
    parser.add_argument("--require-qkv-pattern", choices=("3", "2+1", "1+2", "1+1+1"),
                        help="require at least one complete 6+6+5 Q/K/V chain with this stop pattern")
    parser.add_argument("--page-hold", action="store_true")
    args = parser.parse_args()
    if args.require_opening_split and (args.require_opening or args.require_first_close):
        parser.error("--require-opening-split conflicts with --require-opening and --require-first-close")
    check(args.root, args.require_triple, args.require_opening, args.require_qkv_pattern,
          args.require_output_split, args.require_first_close, args.require_opening_split)
