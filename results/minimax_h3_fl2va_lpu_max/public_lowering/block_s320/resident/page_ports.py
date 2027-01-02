"""Reconcile the page calendar with the actual H3 S320 receiver and MEM issues.

Only bound how much earlier a receiver could open at fixed SR usage. The DDR
model, physical allocator and instruction stream are not changed here.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "compiler/tests"))
from h3_block_evidence import command_rows, fields, records, window
from h3_block_link import require, sha
from h3_block_resident_trace_test import collect_trace, match
from leases import page_times


def page_limits(measured, limits, stage):
    rows = [x for x in records(measured / "receivers.csv") if x["name"] == stage]
    original = list(records(measured / f"{stage}-nvx2.csv"))
    probes = list(records(limits / f"{stage}-limits.csv"))
    require(len(rows) == len(probes) == len(original), "page count changed")
    transfers = page_times(measured, stage, {int(r["binding"]): r for r in probes})
    result = []
    for row, before, probe in zip(rows, original, probes):
        require(dict((k, probe[k]) for k in before) == before, "different SRAM or SR selection")
        require(all(int(row[left]) == int(probe[right]) for left, right in (
            ("binding", "binding"), ("bank", "bank"), ("receive_lease", "launch"),
            ("memory_floor", "mem_floor"), ("epoch_floor", "epoch_floor"),
            ("previous_release", "previous_release"), ("stop", "stop"))),
            "calendar did not reproduce runtime")
        used = transfers[int(row["binding"])]["streams"].split("/")
        require(len(used) == 8 and len(set(used)) == 8, "unexpected physical C2C routes")
        floor = max(int(probe["epoch_floor"]), int(row["first_dma_logical"]))
        first, group, ports, earlier, memory, lease, stop = (
            int(probe[k]) for k in ("first_route", "route_set", "ports_with_first_route",
                                    "previous_release", "mem_floor", "launch", "stop"))
        require(0 <= earlier <= memory <= lease <= stop and first <= ports <= lease
                and first <= group <= lease and max(group, ports, memory) == lease
                and int(probe["lanes"]) >= 8, "inconsistent route set")
        require(max(0, lease - int(row["first_dma_logical"])) == int(row["before_rx"]) and
                max(0, int(row["transport_ready"]) - int(row["deadline"])) == int(row["wait"]),
                "unexpected DMA or wait interval")
        # Suppress port / MEM access floors but keep the old page alive.
        # This is not a valid lease and never goes to the device.
        optimistic = max(floor, group, earlier)
        # Conversely retain every MEM prerequisite and ask when even one
        # reverse route can be used. The result is NOT a valid transfer.
        single = max(floor, ports, memory)
        result.append(dict(stage=stage, binding=int(row["binding"]), bank=int(row["bank"]),
                           wait=int(row["wait"]), stop=stop, epoch=int(probe["epoch_floor"]),
                           first_route=first, calendar_routes=int(probe["lanes"]),
                           used_routes=len(used), route_set=group,
                           ports_with_first=ports,
                           memory=memory, release=earlier, lease=lease,
                           advance_without_mem=max(0, lease - optimistic),
                           advance_one_route=max(0, lease - single)))
    return result


def page_touches(run, graph, pages):
    timing, _ = window(run)
    ticks, actual = collect_trace(run, timing)
    queues = {}
    for path in (run / "task0" / "icu").glob("mem_?_slice*_bank*.icu.csv"):
        name = path.name.split(".")[0]
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)", name).groups()
        key = int(bank), "EW".index(side), int(sl)
        queue = []
        for cmd in command_rows(path.parent, name, "execution"):
            args = fields(cmd["details"])
            key_pc = (*key, int(args["command_ordinal"]))
            first, end = int(cmd["start_cycle"]), 1 + int(cmd["end_cycle"])
            if queue:
                require(first >= queue[-1]["end"], "overlapping queue macros")
            queue.append(dict(first=first, end=end, cmd=cmd, pc=key_pc, args=args))
        queues[key] = queue
    require(len(queues) == 176, "unexpected MAX port inventory")
    placements = {x["binding"]: x for x in graph["weight_page_placements"]}
    nodes = graph["nodes"]
    scores = []
    for home in graph["memory_resource_allocations"]:
        if re.fullmatch(r"graph\.\d+:0", home["name"]):
            src = nodes[int(home["name"].split(".")[1].split(":")[0])]
            head = re.search(r"\.h(\d+)\.q0\.qk0$", src["name"])
            if head:
                scores.append((home, src, int(head[1])))
    require(len(scores) == 56, "not the 56-head S320 image")

    def check_train(item):
        c, info = item["cmd"], item["args"]
        require(item["end"] - item["first"] == 320 and c["count0"] == "320" and
                c["count1"] == c["count2"] == c["cycle_stride0"] == "1" and
                info["induction_target"] == info["induction_stride0"] == "1",
                "not a contiguous score plane")
        match(actual[item["pc"]], c["opcode"], info["stream"],
              ticks[item["first"]:item["end"]], item["pc"])

    first_output = max(n["node"] for _, n, _ in scores)
    outputs = [x["binding"] for x in pages if x["stage"] == "attention" and
               placements[x["binding"]]["consumer_node"] > first_output]
    require(len(outputs) >= 3, "missing output projection")
    records_out = []
    for probe in pages:
        if probe["stage"] != "attention":
            continue
        binding = probe["binding"]
        page = placements[binding]
        is_output = binding in outputs
        if probe["advance_without_mem"] < 1000 and binding not in outputs[:3]:
            continue
        last = probe["memory"]
        require(page["bank"] == probe["bank"] and page["base_row"] >= 1024,
                "unexpected page placement")
        found = []
        for side in (0, 1):
            for sl in page["slices"]:
                queue = queues[probe["bank"], side, sl]
                seen = [i for i, m in enumerate(queue) if m["first"] < probe["stop"]]
                if not seen:
                    continue
                i = seen[-1]
                m = queue[i]
                require(m["end"] <= last, "late access after calendar MEM floor")
                if m["end"] != last:
                    continue
                check_train(m)
                base = int(m["args"]["address_base"])
                require(base + 320 <= page["base_row"], "score occupies weight bytes")
                writer = next(y for y in reversed(queue[:i + 1])
                              if y["cmd"]["opcode"].startswith("MEM_WRITE") and
                              int(y["args"]["address_base"]) == base)
                check_train(writer)
                for middle in queue[:i]:
                    if (middle["first"] < writer["end"] or
                            not middle["cmd"]["opcode"].startswith("MEM_WRITE")):
                        continue
                    a = middle["args"]
                    cmd = middle["cmd"]
                    require(cmd["count2"] == "1" and a["induction_target"] == "1",
                            "unknown intervening write mode")
                    for outer in range(int(cmd["count1"])):
                        addr = int(a["address_base"]) + outer * int(a["induction_stride1"])
                        require(all(not base <= addr + j * int(a["induction_stride0"]) < base + 320
                                    for j in range(int(cmd["count0"]))), "score overwritten")
                possible = [(s, n, h) for s, n, h in scores
                            if s["base_row"] == base and s["banks"] == [probe["bank"]]
                            and s["side"] == ("west" if side else "east")
                            and sl in s["slices"] and s["rows"] == 320
                            and n["start"] <= writer["first"] < writer["end"] <= n["end"]]
                require(len(possible) == 1, "ambiguous QK writer")
                home, node, head = possible[0]
                found.append(dict(side="EW"[side], slice=sl, head=head, base=base,
                                  node=node["node"], producer_pc=writer["pc"][-1],
                                  producer_start=writer["first"], pc=m["pc"][-1],
                                  op=m["cmd"]["opcode"], stream=m["args"]["stream"],
                                  start=m["first"], end=last, wall_last=int(ticks[last - 1])))
        require(found and all(sum(i["head"] == head for i in found) == 4
                              for head in {i["head"] for i in found}), "incomplete FP32 read/write")
        records_out.append(dict(binding=binding, output=is_output, bank=probe["bank"],
                                heads=sorted({r["head"] for r in found}), ports=found))
    return records_out


def audit(root, programs, limits, output):
    pages = page_limits(root, limits, "attention") + page_limits(root, limits, "ffn")
    require(len(pages) == 169, "wrong test case or page count")
    dev = programs / "attention" / "device"
    src = dev / "graph_plan.json"
    run = root / "run1" / "attention"
    checks = page_touches(run, json.loads(src.read_bytes()), pages)
    result = dict(
        graph=sha(src), pipeline=sha(run / "runtime.pipeline.csv"),
        task=sha(dev / "task0.ftlpu"), uses=len(pages), scores=checks,
        page_wait=sum(r["wait"] for r in pages),
    )
    with output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(pages[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(pages)
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8",
                                           newline="\n")
    print(result["uses"], result["page_wait"], [(x["binding"], x["heads"]) for x in checks])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "programs", "limits", "output"):
        parser.add_argument(key, type=Path)
    audit(**vars(parser.parse_args()))
