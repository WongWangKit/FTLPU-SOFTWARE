"""Audit the optional artifacts from program_load_runtime_test (no lowering)."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def instances(row):
    assert row['pattern'] in ('single', 'repeat', 'repeat2d')
    for outer in range(int(row['outer_count'])):
        for inner in range(int(row['inner_count'])):
            if outer == 0 and inner == 0 and int(row['skip_first']):
                continue
            offset = outer * int(row['outer_interval']) + inner * int(row['inner_interval'])
            yield int(row['start']) + offset, int(row['end']) + offset


def main():
    root = Path(sys.argv[1]).resolve()
    actual = rows(root / 'runtime.pipeline.csv')
    reference = rows(root / 'continuous.pipeline.csv')
    reloads = sorted(interval for row in actual if row['resource'] == 'ICU.Reload'
                     for interval in instances(row))
    summary = json.loads((root / 'summary.json').read_text())
    assert len(reloads) == summary['reload_count'] == 2
    assert sum(end - start for start, end in reloads) == summary['reload_cycles']
    assert all(a[1] <= b[0] for a, b in zip(reloads, reloads[1:]))

    def issues(trace, remove_reload):
        result = []
        for row in trace:
            if not row['resource'].startswith(('MEM.', 'MXM.', 'VXM.', 'SXM.')):
                continue
            detail = re.sub(r' pc=\d+', '', row['detail'])
            detail = re.sub(r' source=runtime issues=\d+', '', detail)
            for start, end in instances(row):
                if remove_reload:
                    assert not any(start < b and end > a for a, b in reloads), (row, reloads)
                    elapsed = sum(b - a for a, b in reloads if b <= start)
                    start -= elapsed
                    end -= elapsed
                result.extend((cycle, row['resource'], detail) for cycle in range(start, end))
        return sorted(result)

    expected_issues = issues(reference, False)
    actual_issues = issues(actual, True)
    assert actual_issues == expected_issues, 'Reload changed FU issue order/timing or repeated stale traces'
    accumulator = rows(root / 'accumulator.csv')
    assert accumulator and all(float(r['continuous_fp32']) == float(r['reloaded_fp32']) for r in accumulator)
    segments = rows(root / 'runtime_icu_programs/compute_imem_segments.csv')
    assert len(segments) == 3 and all(r['capacity_checked'] == '1' for r in segments)
    assert int(segments[-1]['logical_end_exclusive']) == summary['logical_cycles']
    summary['timing'] = {'trace_end_exclusive': max(end for row in actual for _, end in instances(row))}
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    report = dict(status='passed', scope=summary['scope'], reload_intervals=reloads,
                  identical_fu_issues=len(actual_issues), accumulator_values=len(accumulator),
                  physical_segments=len(segments), files={})
    for name in ('program.ftlpu', 'runtime.pipeline.csv', 'continuous.pipeline.csv', 'accumulator.csv'):
        report['files'][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    (root / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
