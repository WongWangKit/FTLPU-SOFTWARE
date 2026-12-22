"""Check real MAX WS epochs, including a resident compute from the prior weight page."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from h3_vxm_column_evidence import MXM, VXM, ranges, csv_rows


def check(root, pages, expect_pipeline):
    root = Path(root)
    audit = json.loads((root/'audit.json').read_bytes())['candidate']
    begin, end = audit['invocation']
    stages = ('Parameter', 'Load', 'Dequant', 'Compute')
    observed = {name: np.zeros(end, bool) for name in VXM + ['ICU.PageReadyWait']}
    for channel in MXM:
        for op in (*stages, 'WeightIngress'):
            observed[channel.replace('Compute', op)] = np.zeros(end, bool)
    for r in csv_rows((root/'actual/runtime.pipeline.csv').read_bytes()):
        if r['resource'] in observed:
            for lo, hi in ranges(r):
                observed[r['resource']][lo:hi] = True
    matrix = np.any([observed[k] for k in MXM], axis=0)
    vector = np.any([observed[k] for k in VXM], axis=0)
    net = ~(observed['ICU.PageReadyWait'] & ~matrix & ~vector)
    net[:begin] = False
    assert net.sum() == audit['compute_window']['cycles']
    dt = np.flatnonzero(net)
    mx, vx = matrix[net], vector[net]
    idle = ~mx & ~vx
    weight = np.any([v[net] for k, v in observed.items()
                     if k.endswith(('Parameter', 'Load', 'Dequant', 'WeightIngress'))], axis=0)
    dq_mask = np.any([v[net] for k, v in observed.items() if k.endswith('.Dequant')], axis=0)
    stops = np.array([int(p['stop']) for p in pages])
    assert len(stops) == 107 and np.all(np.diff(stops) > 99)
    tiles = [[] for _ in pages]
    path = root/'actual/task0/runtime_icu_programs/native_mxm_runs.csv'
    with path.open(encoding='utf8') as f:
        records = list(csv.DictReader(f))
    assert len(records) == 2295 * 5
    # Match by native unit and command ordinal. Never assign by Compute time alone.
    for unit, resource in enumerate(MXM):
        ops = [r for r in records if int(r['unit']) == unit]
        busy = {name: np.zeros(len(mx), bool) for name in stages}
        live_until = [-1, -1]
        for j in range(0, len(ops), 5):
            seq = ops[j:j+5]
            assert [r['stream'] for r in seq] == [s.lower() for s in stages] + ['backend']
            assert [int(r['count']) for r in seq] == [1, 1, 320, 320, 320]
            assert all(int(r['interval']) == 1 for r in seq)
            param, load, dq, calc, back = [int(r['start']) for r in seq]
            bank = int(seq[0]['parameter_buffer'])
            assert bank == int(seq[1]['effective_weight_buffer']) == int(seq[2]['parameter_buffer'])
            assert bank == int(seq[3]['effective_weight_buffer']) and param >= live_until[bank]
            live_until[bank] = calc + 320
            assert load == dq == param+1 and calc >= param+327 and back == calc+87
            i, k = np.searchsorted(stops, [param, calc], side='right') - 1
            assert 0 <= i <= k <= i+1
            if i != k:
                assert dq+320 <= stops[k]-99 and calc >= stops[k]
            if k+1 < len(pages):
                assert back+320 <= stops[k+1]-99
            tiles[i].append((param, calc, unit, seq[4]['backend_op']))
            for name, r in zip(stages, seq):
                t = int(r['start'])
                span = slice(t, t+int(r['count']))
                assert not busy[name][span].any()
                busy[name][span] = True
        for name in stages:
            assert np.array_equal(busy[name], observed[resource.replace('Compute', name)][net]), (unit, name)
    result = []
    for i in range(1, len(pages)):
        first = min(a for a, *_ in tiles[i])
        own = min(c for _, c, *_ in tiles[i])
        stop = int(stops[i])
        held = [(c,u,op) for _,c,u,op in tiles[i-1] if c >= stop]
        new = int(np.flatnonzero(mx[stop:])[0]) + stop
        assert first >= stop and first < own and new <= own
        last_parameter = max(a for a, *_ in tiles[i-1])
        expected = [(c,u,op) for a,c,u,op in tiles[i-1] if a >= last_parameter-1]
        covered = (held == expected and all(c == first for c,_,_ in held)
                   and new == first and mx[first:first+320].all())
        if expect_pipeline:
            assert covered, (i, stop, first, new, held)
        result.append(dict(index=i, binding=pages[i]['binding'], stop=stop, actual_stop=int(dt[stop]),
                           parameter=first, first_compute=new, first_own_compute=own,
                           parameter_wait=max(new-first, 0), retained_units=len(held),
                           return_kind=held[0][2] if held else '', covered=int(covered),
                           launch_idle=int(idle[stop:new].sum()),
                           launch_weight_idle=int((idle & weight)[stop:new].sum()),
                           seam_idle=int(idle[first:own].sum()),
                           seam_weight_idle=int((idle & weight)[first:own].sum()),
                           seam_dequant_idle=int((idle & dq_mask)[first:own].sum()),
                           wait=int(pages[i]['pure_wait'])))
    assert not expect_pipeline or not sum(r['launch_weight_idle'] for r in result)
    return result


if __name__ == '__main__':
    root, pages, report, expected = sys.argv[1:]
    with Path(pages).open(encoding='utf-8-sig') as f:
        result = check(root, list(csv.DictReader(f)), expected == 'all')
    with Path(report).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    print({k:sum(r[k] for r in result) for k in ('covered','parameter_wait','launch_idle',
                                                'launch_weight_idle','seam_idle','seam_weight_idle','seam_dequant_idle')})
