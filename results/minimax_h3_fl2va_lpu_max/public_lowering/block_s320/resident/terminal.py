"""Audit terminal NVX2 trains against the linked VXM and MEM issue calendars."""
from collections import defaultdict, Counter
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "compiler/tests"))
from h3_block_link import load, require, sha
from h3_block_evidence import check_terminal_columns, command_rows, fields, records


def stage(root, compiled, name):
    d = root / "run1" / name / "task0"
    icu = d / "icu"
    graph = compiled / name / "device/graph_plan.json"
    require(sha(d / "actual.runtime.ftlpu") == load(root / "summary.json")["packages"][name]["runtime_image"],
            "different runtime output")
    pcs = list(records(icu / "vxm_program.csv"))
    cols = defaultdict(list)
    for c in records(icu / "vxm_columns.csv"):
        cols[int(c["pc"])].append(c)
    result = check_terminal_columns(name, pcs, cols)
    pc0 = len(pcs) - result["terminal_frames"]
    events = {int(c["accept_cycle"]): int(c["pc"]) for c in pcs[pc0:]}
    frames = defaultdict(list)
    for r in load(graph)["physical_schedule"]["regions"]:
        if "frame_owner" in r and r["start"] in events:
            frames[r["start"]].append(r)
    require(set(events) == set(frames), "missing terminal frame")
    first = min(events)
    # ICU end_cycle names the final issue, so add one before comparing
    # half-open intervals. Check every queue separately, across frames.
    issues, q_gaps, bursts = [], [], []
    for path in sorted(icu.glob("mem_*.icu.csv")):
        queue = path.name.split(".")[0]
        prev = prev_read = None
        for op in command_rows(icu, queue, "execution"):
            start = int(op["start_cycle"])
            end = int(op["end_cycle"]) + 1
            if end <= first:
                prev = end
                continue
            require(first <= start < end, "MEM crosses the terminal prefix")
            stream = fields(op["details"]).get("stream")
            frame = max(t for t in frames if t <= start)
            if prev is not None:
                if prev_read and prev_read[0] == frame and prev_read[1] == stream and op["opcode"] == "MEM_READ_MACRO":
                    # Distinct segments of a broadcast can follow one another
                    # continuously on one port. The next macro may be fetched
                    # during the previous train, never interleaved with it.
                    require(start >= prev and start - prev_read[2] >= 12, "bad broadcast continuation")
                    bursts.append(start - prev_read[2])
                else:
                    q_gaps.append(start - prev)
            prev_read = (frame, stream, start) if op["opcode"] == "MEM_READ_MACRO" else None
            prev = end
            issues.append((start, end, op["opcode"]))
    require(q_gaps and min(q_gaps) >= 12, "short MEM refill")
    aft, before, free, early, leads, times = [], [], [], [], [], []
    end, pending = None, None
    for start in sorted(events):
        pc, rows = events[start], frames[start]
        chain = cols[pc]
        require(len({(r["frame_owner"], r["parallel_columns"], r["end"], r.get("column_issue_advance", 0))
                     for r in rows}) == 1, "inconsistent batch")
        require(len(rows) == rows[0]["parallel_columns"] and
                sum(int(c["emit"]) for c in chain) == 2 * len(rows), "bad output count")
        if end is not None:
            free.append(start - end)
            early.append(start - pending)
        end = rows[0]["end"]
        lead = rows[0].get("column_issue_advance", 0)
        require(0 <= lead <= 12 and (pc != pc0 or not lead), "unexpected time shift")
        leads.append(lead)
        # A column's result offset and the MEM timestamps refer to SL 0.
        # For MAX, 19 more row clocks are needed at SL 19.
        last = 1 + start + max(int(c["result_offset"]) + int(c["repeat"]) - 1 for c in chain)
        pending = max(v for u, v, op in issues if start <= u < end and op == "MEM_WRITE_MACRO")
        aft.append(end - last - 19)
        before.append(min(int(c["issue_offset"]) for c in chain))
        times.append([pc, start, end, lead, len(rows), pending + 19])
    require(min(aft) >= 0 and min(before) >= 3 and min(free) >= 12 and min(early) >= 19,
            "missing SL drain or VXM refill")
    require(all(sum(start <= u < v <= end for _, start, end, *_ in times) == 1 for u,v,_ in issues),
            "unmatched terminal MEM operation")
    result.update(schedule_source=sha(graph), linked_program=sha(d / "actual.runtime.ftlpu"),
                  actual_vxm=sha(icu / "vxm_program.csv"), actual_columns=sha(icu / "vxm_columns.csv"),
                  first=first, end=end, terminal_mem=len(issues), advances=dict(Counter(leads)),
                  total_advance=sum(leads), min_mem_gap_between_trains=min(q_gaps), min_frame_gap=min(free),
                  min_broadcast_start_interval=min(bursts, default=None), broadcast_continuations=len(bursts),
                  min_issue_offset=min(before), min_frame_end_after_last_column_sl19=min(aft),
                  min_next_accept_after_last_write_sl19=min(early)-19,
                  columns=["pc", "accept", "end", "advance", "trains", "last_write_end_sl19"], rows=times)
    return result


if __name__ == "__main__":
    root, compiled, out = map(Path, sys.argv[1:])
    require(sha(root / "launch.json") == sha(compiled / "launch.json"), "different device programs")
    report = {name: stage(root, compiled, name) for name in ("msa", "res1", "mlp", "res2")}
    for name, row in report.items():
        print(name, row["terminal_frames"], row["total_advance"], row["min_mem_gap_between_trains"],
              row["min_frame_gap"], row["min_next_accept_after_last_write_sl19"])
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")
