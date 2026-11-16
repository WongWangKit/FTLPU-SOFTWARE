"""Audit a retained projection against actual scheduled MEM write domains.

This validates physical addresses from the compiled schedule, not allocator
reservations. Every protected word remains live until its last actual consumer
read. It is a structural regression; dynamic DMA and numerical correctness are
separate checks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re


INTEGER = re.compile(r"(\w+) = (-?\d+) : i64")


def domain(fields):
    for wave in range(fields.get("wave_count", 1)):
        for group in range(fields.get("group_count", 1)):
            for repeat in range(fields.get("repeat_count", 1)):
                yield (
                    fields["cycle"]
                    + repeat * fields.get("repeat_interval", 1)
                    + group * fields.get("group_interval", 1)
                    + wave * fields.get("wave_interval", 1),
                    fields["address"]
                    + repeat * fields.get("address_stride", 0)
                    + group * fields.get("group_address_stride", 0)
                    + wave * fields.get("wave_address_stride", 0),
                )


def address_bounds(fields):
    low = high = fields["address"]
    for prefix, stride in (("repeat", "address_stride"),
                           ("group", "group_address_stride"),
                           ("wave", "wave_address_stride")):
        offset = (fields.get(prefix + "_count", 1) - 1) * fields.get(stride, 0)
        low += min(offset, 0)
        high += max(offset, 0)
    return low, high + 1


def audit(schedule, plan, producer_name, consumer_name):
    producer = next(node for node in plan["nodes"] if node["name"] == producer_name)
    layouts = producer["direct_output_layouts"]
    assert len(layouts) == 1, "select a single-output retained projection"
    home = layouts[0]
    sides = {"east": (0,), "west": (1,), "both": (0, 1)}[home["hemisphere"]]
    queues = {(side, sl, home["bank"]) for side in sides for sl in home["slices"]}
    first_row, last_row = home["base_row"], home["base_row"] + home["rows"]
    copies = [t for t in plan["linker_mem_transports"]
              if t["phase"] == consumer_name and t["source_bank"] == home["bank"]
              and t["source_slice"] == home["slices"][0]
              and first_row <= t["source_row"] < last_row]
    assert copies, "consumer does not materialize the retained projection"
    read_windows = {}
    for copy in copies:
        side = {"east": 0, "west": 1}[copy["source_side"]]
        for sl in home["slices"]:
            read_windows.setdefault((side, sl, home["bank"]), []).append(
                (copy["start"], copy["end"]))

    producer_end = producer["nominal_end"]
    last_read = {}
    candidates = []
    timeline_prefix = 'name = "' + producer_name + "."
    with schedule.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if "ftlpu.schedule.timeline" in line and timeline_prefix in line:
                fields = {key: int(value) for key, value in INTEGER.findall(line)}
                producer_end = max(producer_end, fields["end"])
            if "ftlpu.schedule.mem_transfer" not in line:
                continue
            fields = {key: int(value) for key, value in INTEGER.findall(line)}
            queue = (fields["hemisphere"], fields["slice"], fields.get("bank", 0))
            if queue not in queues:
                continue
            low, high = address_bounds(fields)
            if max(first_row, low) >= min(last_row, high):
                continue
            if 'opcode = "read"' in line:
                if not any(start <= fields["cycle"] <= end
                           for start, end in read_windows.get(queue, ())):
                    continue
                for cycle, row in domain(fields):
                    if first_row <= row < last_row:
                        key = (*queue, row)
                        last_read[key] = max(last_read.get(key, -1), cycle)
            elif 'opcode = "write' in line:
                candidates.append((line_number, queue, fields))

    expected = len(queues) * home["rows"]
    assert len(last_read) == expected, (
        "incomplete actual consumer read coverage", len(last_read), expected)
    conflicts = []
    write_domains = 0
    for line_number, queue, fields in candidates:
        if fields["cycle"] >= max(last_read.values()):
            continue
        domain_conflicts = []
        for cycle, row in domain(fields):
            read_cycle = last_read.get((*queue, row), -1)
            if producer_end < cycle < read_cycle:
                domain_conflicts.append(dict(cycle=cycle, row=row, last_read=read_cycle))
        if domain_conflicts:
            write_domains += 1
            conflicts.append(dict(line=line_number, hemisphere=queue[0], slice=queue[1],
                bank=queue[2], write_domain=fields, overlapping_writes=len(domain_conflicts),
                first=domain_conflicts[0], last=domain_conflicts[-1]))
    return dict(status="failed" if conflicts else "passed", numeric_passed=False,
        scope="Actual compiled MEM writes versus retained projection until each word's last consumer read; dynamic DMA not included",
        producer=producer_name, consumer=consumer_name, home=home,
        producer_schedule_end=producer_end, consumer_words_read=len(last_read),
        overlapping_write_domains=write_domains,
        overlapping_writes=sum(c["overlapping_writes"] for c in conflicts), conflicts=conflicts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("program", "schedule", "graph-plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--producer", required=True)
    parser.add_argument("--consumer", required=True)
    args = parser.parse_args()
    record = audit(args.schedule, json.loads(args.graph_plan.read_text()), args.producer, args.consumer)
    for name in ("program", "schedule", "graph_plan"):
        path = getattr(args, name)
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        record[name + "_sha256"] = digest.hexdigest()
        record[name] = str(path.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({key: record[key] for key in
          ("status", "consumer_words_read", "overlapping_write_domains", "overlapping_writes")}))
    if record["conflicts"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
