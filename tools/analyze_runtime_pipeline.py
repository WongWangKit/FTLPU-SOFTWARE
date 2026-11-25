"""Measure FU issue coverage from an executed runtime.pipeline.csv.

Example: python tools/analyze_runtime_pipeline.py results/new --baseline results/old --lanes 32
Each interval is half-open. Coverage counts the union of busy cycles, independent
of the number of simultaneous issues. It does not measure useful MACs per cycle.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(line for line in stream if not line.startswith('#'))


def windows(row):
    """Physical issue intervals for one single, repeat or repeat2d viewer row."""
    start, end = int(row['start']), int(row['end'])
    inner = int(row.get('inner_count') or 1)
    outer = int(row.get('outer_count') or 1)
    di = int(row.get('inner_interval') or 0)
    do = int(row.get('outer_interval') or 0)
    skip_first = int(row.get('skip_first') or 0) != 0
    if ((row.get('pattern') or 'single').strip().lower() not in ('single', 'repeat', 'repeat2d')
            or end <= start or min(inner, outer) < 1 or min(di, do) < 0
            or (inner > 1 and not di) or (outer > 1 and not do)):
        raise ValueError(f'invalid runtime interval at cycle {start}')
    for j in range(outer):
        for i in range(int(skip_first and not j), inner):
            offset = j * do + i * di
            yield start + offset, end + offset


def merge(intervals):
    result = []
    for a, b in sorted(intervals):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def intersect(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if max(a, c) < min(b, d):
            result.append((max(a, c), min(b, d)))
        if b <= d:
            i += 1
        else:
            j += 1
    return result


def duration(intervals):
    return sum(end - start for start, end in intervals)


def trace_series(path):
    tracks = defaultdict(list)
    for row in read_csv(path):
        resource = row['resource']
        op = row['detail'].split(maxsplit=1)[:1]
        if re.fullmatch(r'MXM\.[EW]\d+\.Compute', resource):
            if op and op[0].startswith('Accumulator'):
                # ACC read/write control also issues on this queue.
                tracks.setdefault(resource, [])
                continue
            if op != ['Compute']:
                resource = 'unclassified.' + resource
        elif re.fullmatch(r'VXM\.C\d+', resource):
            if op == ['bypass']:
                tracks.setdefault(resource, [])
                continue
            if not op:
                raise ValueError(f'missing VXM operation on {resource} at cycle {row["start"]}')
        elif re.fullmatch(r'VXM\.Datapath\.C\d+', resource) or resource == 'VXM.TOPK':
            # Datapath rows in older demos say "actual lane=0" without the
            # operation. Report their occupancy separately from ALU op issues.
            pass
        elif resource.startswith('SXM.'):
            resource = 'sxm'
        elif re.fullmatch(r'MEM\.[EW]\.(Read|Write|WriteTap)(3D)?', resource):
            resource = 'mem_read_or_write'
        elif re.fullmatch(r'MXM\.[EW]\d+\.(Load|Dequant)', resource):
            resource = 'mxm_load_or_dequant'
        elif resource not in ('Session.Invocation', 'ICU.PageReadyWait'):
            continue
        dest = tracks[resource]
        for start, end in windows(row):
            # Consecutive occurrences in one compact row often touch. Other
            # rows can start earlier, so a final sorted union is still needed.
            if dest and dest[-1][0] <= start <= dest[-1][1]:
                dest[-1] = (dest[-1][0], max(end, dest[-1][1]))
            else:
                dest.append((start, end))
    return {name: merge(intervals) for name, intervals in tracks.items()}


def transport_metrics(records, lanes):
    complete = all(isinstance(r.get('vectors'), int) and
                   isinstance(r.get('byte_planes'), int) for r in records)
    vector_planes = sum(r['vectors'] * r['byte_planes'] for r in records) if complete else None
    return {
        'domains': len(records), 'vector_byte_planes': vector_planes,
        'payload_bytes': vector_planes * lanes if vector_planes is not None and lanes else None,
    }


def planned_transports(directory, lanes):
    path = directory / 'graph_plan.json'
    if not path.is_file():
        return None
    records = json.loads(path.read_text(encoding='utf-8-sig')).get('linker_mem_transports')
    if not isinstance(records, list):
        return None
    reasons = defaultdict(list)
    for record in records:
        reasons[record.get('reason') or 'unspecified'].append(record)
    return {'total': transport_metrics(records, lanes),
            'by_reason': {reason: transport_metrics(group, lanes)
                          for reason, group in sorted(reasons.items())}}


def measure(directory, lanes):
    summary_file = directory / 'summary.json'
    summary = json.loads(summary_file.read_text(encoding='utf-8-sig')) if summary_file.is_file() else {}
    timing = summary.get('timing', {})
    runtime = summary.get('runtime', {})
    tracks = trace_series(directory / 'runtime.pipeline.csv')
    session = tracks.pop('Session.Invocation', [])
    waits = tracks.pop('ICU.PageReadyWait', [])
    trace_wait_cycles = duration(waits) if waits else None
    session_cycles = duration(session) if session else None
    reported_invocation = timing.get('invocation_cycles')
    reported_wait = runtime.get('weight_page_runtime_wait_cycles',
                                timing.get('weight_page_wait_cycles'))
    notes = []
    if not session:
        notes.append('No Session.Invocation track; FU issue counts cover the full trace. Invocation coverage is unavailable.')
    if waits and session:
        waits = intersect(session, waits)
        wait_cycles = duration(waits)
    else:
        wait_cycles = reported_wait
    if trace_wait_cycles is not None and session and reported_wait is not None and reported_wait != wait_cycles:
        notes.append('Reported page wait differs from the interval union inside Session.Invocation.')
    if session and reported_invocation is not None and reported_invocation != session_cycles:
        notes.append('Reported invocation cycles differ from the Session.Invocation interval union.')
    if wait_cycles is None:
        notes.append('Page wait is unreported; wait-excluded coverage is unavailable.')
    elif wait_cycles and not waits:
        notes.append('Only a page wait counter is available; overlap with FU issues is unknown.')
    if session:
        tracks = {resource: intersect(session, spans) for resource, spans in tracks.items()}
    mxm_tracks = [v for k, v in tracks.items() if k.startswith('MXM.')]
    vxm_tracks = [v for k, v in tracks.items() if re.fullmatch(r'VXM\.C\d+', k)]
    mxm = merge(x for track in mxm_tracks for x in track)
    vxm = merge(x for track in vxm_tracks for x in track)
    mxm_complete = not any(k.startswith('unclassified.MXM.') for k in tracks)
    if not mxm_complete:
        notes.append('Some MXM.Compute issues have no recognized opcode. Individual compute counts cover recognized Compute issues only.')
    if mxm_tracks and mxm_complete:
        tracks['any_mxm_compute'] = mxm
    if vxm_tracks:
        tracks['any_non_bypass_vxm'] = vxm
    if mxm_tracks and mxm_complete and vxm_tracks:
        tracks['mxm_and_vxm'] = intersect(mxm, vxm)
        tracks['mxm_or_vxm'] = merge([*mxm, *vxm])
    invocation = session_cycles if session else reported_invocation
    denominator = invocation - wait_cycles if invocation is not None and wait_cycles is not None else None
    if denominator is not None and denominator < 0:
        notes.append('Reported wait exceeds the invocation; wait-excluded coverage is unavailable.')
        denominator = None
    exact = bool(session) and (wait_cycles == 0 or bool(waits))
    coverage = {}
    for resource, intervals in sorted(tracks.items()):
        busy = duration(intervals)
        active = busy - duration(intersect(intervals, waits)) if exact else None
        coverage[resource] = {
            'busy_cycles': busy,
            'invocation_fraction': busy / session_cycles if session_cycles else None,
            'busy_cycles_excluding_page_wait': active,
            'invocation_minus_page_wait_fraction': active / denominator if exact and denominator else None,
        }
    return {
        'directory': str(directory.resolve()), 'status': summary.get('status'),
        'notes': notes, 'session_ranges': session,
        'timing': {
            'invocation_cycles': invocation,
            'invocation_excluding_page_wait_cycles': denominator,
            'page_wait_cycles': wait_cycles, 'reported_page_wait_cycles': reported_wait,
            'observed_page_wait_cycles_whole_trace': trace_wait_cycles,
            'initial_ingress_cycles': timing.get('initial_ingress_cycles'),
            'cold_cycles_through_compute': timing.get('cold_cycles_through_compute'),
            'diagnostic_readback_cycles': timing.get('diagnostic_readback_cycles'),
        },
        'fu_issue_coverage': coverage,
        'planned_mem_transports': planned_transports(directory, lanes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='results directory containing runtime.pipeline.csv')
    parser.add_argument('--baseline', type=Path, help='also measure the baseline under the same metric definitions')
    parser.add_argument('--lanes', type=int, help='verified target vector lanes; enables planned payload bytes')
    parser.add_argument('--output', type=Path, help='write the JSON report here (default: stdout)')
    args = parser.parse_args()
    if args.lanes is not None and args.lanes <= 0:
        parser.error('--lanes must be positive')
    report = {'lanes': args.lanes, 'current': measure(args.directory, args.lanes)}
    if args.baseline:
        report['baseline'] = measure(args.baseline, args.lanes)
        baseline = report['baseline']['timing']
        report['timing_delta_current_minus_baseline'] = {
            key: value - baseline[key] for key, value in report['current']['timing'].items()
            if value is not None and baseline[key] is not None}
    result = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(result + '\n', encoding='utf-8')
    else:
        print(result)


if __name__ == '__main__':
    main()
