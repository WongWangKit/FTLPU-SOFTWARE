"""Locate each observed arithmetic-idle interval on the compiler timeline."""
import argparse
import bisect
import csv
import gzip
import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    if not records:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, records[0])
        writer.writeheader()
        writer.writerows(records)


def query_schedules(folder):
    manifest = json.loads((folder / "compiled_manifest.json").read_bytes())
    raw = (folder / "kv_ingress.plan").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["ingress_plan_sha256"]
    lines = iter(raw.decode().splitlines())
    version, mode, *_ = next(lines).split()
    if version not in ("causal_kv_v1", "causal_kv_v2") or mode != "static":
        raise ValueError(f"unsupported staged index plan {version} {mode}")
    directories = []
    for query in range(manifest["tokens"]):
        index, _, count, pages = map(int, next(lines).split())
        assert index == query and len(next(lines).split()) == count
        for _ in range(pages):
            _, segments = map(int, next(lines).split())
            for _ in range(segments):
                next(lines)
        part = Path(f"core{count}") / "program.ftlpu"
        with (folder / part).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == manifest["programs"][str(part)]
        directories.append(part.parent.name)
    assert not any(line.strip() for line in lines)
    return directories


def clock_segments(folder, ready):
    pauses = []
    calls = []
    with (folder / "runtime.pipeline.csv").open(encoding="utf-8-sig", newline="") as stream:
        header = next(stream)
        selected = (line for line in stream if "ICU." in line or "Session.Invocation" in line)
        for row in csv.DictReader(selected, fieldnames=next(csv.reader([header]))):
            start, end = int(row["start"]), int(row["end"])
            name = row["resource"]
            if name == "Session.Invocation":
                index = int(re.search(r"index=(\d+)", row["detail"])[1])
                calls.append((start, end, index))
            elif name in ("ICU.PageReadyWait", "ICU.ImemLoadWait", "ICU.Reload"):
                step, pitch = int(row["inner_interval"]), int(row["outer_interval"])
                for j in range(int(row["outer_count"])):
                    for i in range(int(row["inner_count"])):
                        if i == j == 0 and int(row["skip_first"]):
                            continue
                        offset = i * step + j * pitch
                        pauses.append((start + offset, end + offset))
    calls.sort()
    if not calls or calls[-1][1] != ready:
        raise ValueError(f"ambiguous invocation boundaries {calls} vs {ready}")
    log = (folder / "execution.log").read_text(encoding="utf-8", errors="replace")
    if len(calls) == 1:
        directories = [""]
        count = re.findall(r"^cycles=(\d+)\s+outputs=", log, re.M)
        expected = {0: int(count[-1])} if count else {}
    else:
        directories = query_schedules(folder)
        assert len(directories) == len(calls)
        expected = {int(i): int(n) for i, tick, n in re.findall(
            r"FTLPU invocation (\d+): execution cycle=(\d+)/(\d+)", log) if tick == n}
    segments = []
    previous = 0
    for ordinal, (first, end, index) in enumerate(calls):
        assert index == ordinal and previous <= first < end
        if previous < first:
            label = "before_invocation" if ordinal == 0 else "between_query_invocations"
            segments.append((previous, first, None, label))
        runs, logical = invocation_clock(first, end, pauses, directories[ordinal])
        if expected.get(index) != logical:
            raise ValueError(f"invocation {index}: elapsed less union of waits = {logical}, runner cycles = {expected.get(index)}")
        segments.extend(runs)
        previous = end
    return segments


def invocation_clock(first, end, pauses, directory):
    merged = []
    for a, b in sorted(pauses):
        a, b = max(a, first), min(b, end)
        if a >= b:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    segments = []
    cursor, logical = first, 0
    for a, b in merged + [(end, end)]:
        if a > cursor:
            segments.append((cursor, a, logical, directory))
            logical += a - cursor
        if b > a:
            segments.append((a, b, None, "hardware_wait"))
        cursor = b
    return segments, logical


def schedule_segments(folder):
    pattern = re.compile(r'end = (\d+) : i64, name = "([^"]+)", start = (\d+)')
    ranges = []
    bounds = set()
    with (folder / "decoder_layer.schedule.mlir").open(encoding="utf-8") as stream:
        for line in stream:
            if "ftlpu.schedule.timeline" not in line:
                continue
            m = pattern.search(line)
            if not m:
                raise ValueError("unknown schedule timeline syntax")
            a, b, name = int(m[3]), int(m[1]), m[2]
            if b > a:
                ranges.append((a, b, name))
                bounds.update((a, b))
    if not ranges:
        raise ValueError("no compiler timeline")
    # For nested scopes attribute each tick once to the most specific interval.
    ranges.sort()
    bounds = sorted(bounds)
    cursor, active, runs = 0, [], []
    for a, b in zip(bounds, bounds[1:]):
        while cursor < len(ranges) and ranges[cursor][0] <= a:
            start, end, name = ranges[cursor]
            heapq.heappush(active, (end - start, name, end))
            cursor += 1
        while active and active[0][2] <= a:
            heapq.heappop(active)
        label = active[0][1] if active else "between_compiler_scopes"
        if runs and runs[-1][2] == label:
            runs[-1] = (runs[-1][0], b, label)
        else:
            runs.append((a, b, label))
    return runs


def physical_scopes(folder, ready):
    clock = clock_segments(folder, ready)
    schedules = {}
    result = []
    for a, b, logical, label in clock:
        if logical is None:
            result.append((a, b, label))
            continue
        if label not in schedules:
            schedule = schedule_segments(folder / label)
            schedules[label] = schedule, [s[0] for s in schedule]
        schedule, starts = schedules[label]
        tick = logical
        stop = logical + b - a
        index = max(0, bisect.bisect_right(starts, logical) - 1)
        while tick < stop:
            if index >= len(schedule):
                until, label = stop, "between_compiler_scopes"
            elif tick < schedule[index][0]:
                until, label = min(stop, schedule[index][0]), "between_compiler_scopes"
            else:
                until, label = min(stop, schedule[index][1]), schedule[index][2]
                index += 1
            if until > tick:
                result.append((a + tick - logical, a + until - logical, label))
            tick = max(tick, until)
    assert result[0][0] == 0 and result[-1][1] == ready
    assert all(x[1] == y[0] for x, y in zip(result, result[1:]))
    return result


def attribute(root):
    gaps = defaultdict(list)
    for gap in rows(root / "gaps.csv"):
        gaps[gap["case"], gap["stage"]].append(gap)
    sources = {(r["case"], r["stage"]): Path(r["graph"]).parent for r in rows(root / "icu_sources.csv")}
    stages, ranked = [], []
    totals = Counter()
    with gzip.open(root / "operator_intervals.csv.gz", "wt", newline="", compresslevel=1, encoding="utf-8") as stream:
        detail = csv.writer(stream)
        detail.writerow(["case", "stage", "gap_start", "gap_end_exclusive", "start", "end_exclusive", "cycles", "scope"])
        for stage in rows(root / "stages.csv"):
            key = stage["case"], stage["stage"]
            base, ready = int(stage["start"]), int(stage["cold"])
            try:
                scopes = physical_scopes(sources[key], ready)
                status = "matched"
            except (OSError, ValueError) as error:
                status = str(error)
                scopes = [(0, ready, "unverified_clock_or_schedule")]
            starts = [a for a, _, _ in scopes]
            count = 0
            for gap in gaps[key]:
                a, b = int(gap["start"]), int(gap["end_exclusive"])
                if a >= base + ready:
                    assert gap["dominant"] == "output_readback"
                    detail.writerow([*key, a, b, a, b, b-a, "output_readback"])
                    ranked.append(dict(**gap, scope="output_readback", scope_cycles=b-a, distinct_scopes=1))
                    continue
                i = bisect.bisect_right(starts, a - base) - 1
                parts = Counter()
                while i < len(scopes) and base + scopes[i][0] < b:
                    x, y, name = scopes[i]
                    start, end = max(a, base + x), min(b, base + y)
                    n = end - start
                    assert n > 0, (key, base, a, b, i, scopes[i], scopes[:1])
                    detail.writerow([*key, a, b, start, end, n, name])
                    parts[name] += n
                    # Retain the whole operation in detail; coalesce its numbered tiles here.
                    family = re.sub(r"\d+", "#", name)
                    totals[(*key, family)] += n
                    i += 1
                assert sum(parts.values()) == b - a
                count += b - a
                top, ticks = parts.most_common(1)[0]
                ranked.append(dict(**gap, scope=top, scope_cycles=ticks, distinct_scopes=len(parts)))
            assert count == int(stage["idle"])
            stages.append(dict(case=key[0], stage=key[1], idle=count, clock_check=status))
    write(root / "operator_clock_checks.csv", stages)
    write(root / "operator_gaps.csv", sorted(ranked, key=lambda r: -int(r["cycles"])))
    write(root / "operator_totals.csv", [dict(case=k[0], stage=k[1], scope_family=k[2], idle=n)
                                         for k, n in totals.most_common()])
    print(f"{len(ranked)} gaps, {sum(int(s['idle']) for s in stages)} cycles, "
          f"{sum(s['clock_check']=='matched' for s in stages)}/{len(stages)} clocks matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    attribute(parser.parse_args().root)
