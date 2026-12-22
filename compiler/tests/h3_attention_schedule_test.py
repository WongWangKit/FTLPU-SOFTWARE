"""Compare a MAX S320 projected-attention package to the unshared baseline.

This test reads compiler and device evidence only. Use --live after exporting
the actual runtime ICU program. The performance gate includes initial ingress.
"""
import argparse
import collections
import hashlib
import json
import re
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def inspect(root):
    graph = read(root / 'graph_plan.json')
    files = [Path(x) for x in (root / 'inputs.txt').read_text().splitlines()]
    ids = {s['binding_index']: s for s in graph['input_sources']}
    check(set(ids) == set(range(len(files))), 'missing physical inputs')
    def identity(i):
        s = ids[i]
        return (s['logical_argument'], s['source_offset'], s['source_contiguous'],
                s['dtype'], tuple(s['shape']), digest(files[i]))
    gains, others = collections.Counter(), collections.Counter()
    for i, s in ids.items():
        is_gain = s['logical_argument'] in (3, 5) and s['shape'] == [128, 320]
        (gains if is_gain else others)[identity(i)] += 1
    pages = [identity(p['binding']) for p in graph['weight_page_placements']]
    check(len(pages) == 64, 'W8 page count')
    groups = collections.Counter()
    spans = collections.Counter()
    for n in graph['nodes']:
        name = n['name']
        if '.softmax.' in name:
            groups[name.split('.softmax.')[1]] += 1
            spans[name.split('.softmax.')[1]] += n.get('nominal_end', 0) - n.get('nominal_start', 0)
    check(len(groups) > 0 and all(n == 56 for n in groups.values()), 'incomplete head coverage')
    return gains, others, pages, groups, {
        'image': digest(root / 'task0.ftlpu'),
        'package': digest(root / 'model.ftlpum'),
        'bindings': len(files),
        'bytes': sum(p.stat().st_size for p in files),
        'copies': len(graph['linker_mem_transports']),
        'nominal_end': graph['nodes'][-1]['nominal_end'],
        'softmax_spans': dict(spans),
    }


def measured(directory, static, gate):
    audit = read(directory / 'device-audit.json')
    result = directory / 'actual' if (directory / 'actual').exists() else directory
    check(audit['image'] == static['image'] and audit['package'] == static['package'], 'wrong package')
    check(digest(result / 'output0.bin') == audit['reference'] == audit['outputs'][0], 'FP32 mismatch')
    check(digest(result / 'runtime.pipeline.csv') == audit['pipeline'], 'runtime trace mismatch')
    check(int(audit['runtime']['host_operations']) == 0, 'host operation')
    u = audit['utilization']
    net, gross = u['compute_window'], u['input_to_output_ready']
    slots = sum(value for key, value in u['active'].items() if key.startswith('MXM.') and key.endswith('.Compute'))
    check(slots == net['mxm_slot_cycles'] == 525568, 'unexpected MXM work')
    for window in (gross, net):
        check(abs(window['mxm'] - slots / (4 * window['cycles'])) < 1e-10, 'incorrect utilization')
    logs = (directory / 'execution.log').read_text().splitlines()
    def records(key):
        return [dict((k, int(v)) for k, v in re.findall(r'(\w+)=(\d+)', line))
                for line in logs if key in line]
    pages = records('executable page plan:')
    events = records('executable page complete:')
    check(len(events) == len(pages) == 64 and all(p['segments'] == 16 for p in pages), 'paging')
    check(all(a['transport_ready'] <= b['actual_start'] for a, b in zip(events, events[1:])),
          'concurrent page transfers require a new bandwidth analysis')
    service = sum(p['transport_ready'] - p['actual_start'] for p in events)
    return {'timing': audit['timing'], 'gross': gross, 'net': net, 'runner': audit['runner'],
            'logical_inputs': audit['logical_inputs'], 'target': audit['target'],
            'weight_bytes': sum(p['physical_bytes'] for p in pages),
            'weight_transport_cycles': service, 'upper_bound_same_transfers': slots / (4 * service),
            'budget_cycles': int(slots / (4 * gate)), 'performance_passed': gross['mxm'] >= gate}


def check_folded_reductions(path):
    with (path / 'plan.mlir').open(encoding='utf-8') as stream:
        header = next(stream)
        check('ftlpu.plan.paired_softmax_rows' in header, 'missing paired strategy')
        direct = set()
        for line in stream:
            if 'ftlpu.plan.handoff' not in line or '.softmax.' not in line:
                continue
            m = re.search(r'consumer = "([^"]+\.softmax\.[^"]+\.sum)"', line)
            if not m:
                continue
            check('kind = "direct_read"' in line and 'contract = "read_serial_identity"' in line,
                  'a mirrored reduction unexpectedly copies its input')
            runs = re.search(r'runs = array<i64: ([^>]+)>', line)
            check(runs is not None, 'no folded row evidence')
            actual = [int(x) for x in runs[1].split(',')]
            expected = []
            for row in range(320):
                src = (row % 160) * 640 + (row // 160) * 320
                expected.extend([row * 320, src, 320, 1])
            check(actual == expected, 'incorrect key order at ' + m[1])
            check(m[1] not in direct, 'duplicate reduction')
            direct.add(m[1])
    check(len(direct) == 56, 'incomplete direct reduction coverage')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('baseline', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--live', nargs=2, type=Path)
    p.add_argument('--goal', default=0.80, type=float)
    args = p.parse_args()
    a, b = inspect(args.baseline), inspect(args.candidate)
    check(len(a[0]) == 2 and set(a[0].values()) == {56}, 'expected two repeated gain tables')
    check(set(a[0]) == set(b[0]) and set(b[0].values()) == {1}, 'gain reuse or source mismatch')
    check(a[1:4] == b[1:4], 'non-gain argument, W8 page order or softmax arithmetic changed')
    check_folded_reductions(args.candidate)
    report = {'baseline': a[4], 'candidate': b[4], 'runtime_verified': False}
    if args.live:
        old = measured(args.live[0], a[4], args.goal)
        new = measured(args.live[1], b[4], args.goal)
        for key in ('logical_inputs', 'target', 'runner', 'weight_bytes'):
            check(old[key] == new[key], key)
        report.update(runtime_verified=True, before=old, after=new)
    print(json.dumps(report, indent=2))
    if args.live and not new['performance_passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
