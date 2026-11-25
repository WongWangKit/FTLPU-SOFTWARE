"""Compare recorded Engram runs; never schedules or changes device execution."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def overlap_cycles(path, cycles):
    mxm, vxm = np.zeros(cycles, dtype=bool), np.zeros(cycles, dtype=bool)
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            resource = row['resource']
            if resource.startswith('MXM.') and resource.endswith('.Compute'):
                active = mxm
            elif resource.startswith('VXM.') and row['detail'].split()[0] != 'bypass':
                active = vxm
            else:
                continue
            assert row['induction'] == 'none', 'Unsupported time induction in trace audit'
            start, end = int(row['start']), int(row['end'])
            inner, outer = int(row['inner_count']), int(row['outer_count'])
            skip = int(row['skip_first'])
            for j in range(outer):
                for i in range(inner):
                    if j * inner + i < skip:
                        continue
                    offset = j * int(row['outer_interval']) + i * int(row['inner_interval'])
                    assert 0 <= start + offset <= end + offset <= cycles
                    active[start + offset:end + offset] = True
    intersection = np.flatnonzero(mxm & vxm)
    return dict(mxm_compute_active_cycles=int(mxm.sum()),
                vxm_arithmetic_active_cycles=int(vxm.sum()),
                simultaneous_compute_cycles=int(intersection.size),
                simultaneous_range=([int(intersection[0]), int(intersection[-1]) + 1]
                                    if intersection.size else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.result_dir.resolve()
    baseline = root / 'baseline_before_fusion'
    runs = {}
    for name, folder in [('before', baseline), ('after', root)]:
        summary = json.loads((folder / 'summary.json').read_text())
        assert summary['status'] == 'passed', summary['status']
        graph = json.loads((folder / 'graph_plan.json').read_text())
        index = folder / ('icu_index.csv' if name == 'before' else 'runtime_icu_programs/index.csv')
        with index.open(newline='') as stream:
            queues = list(csv.DictReader(stream))
        instructions = {key: sum(int(q[key]) for q in queues)
                        for key in ('coarse_instructions', 'imem_words', 'expanded_fu_issues')}
        runs[name] = dict(runtime=summary['runtime'], timing=summary['timing'], metrics=summary['metrics'],
                          icu=instructions,
                          graph_nodes=len(graph['nodes']),
                          materialized_joins=sum(n.get('access_decision') == 'consumer_requires_materialized_layout'
                                                 for n in graph['nodes']),
                          trace=overlap_cycles(folder / 'runtime.pipeline.csv', summary['timing']['trace_end_exclusive']))
    same = [(root / f'actual.{i}.bin').read_bytes() == (baseline / f'actual.{i}.bin').read_bytes() for i in range(3)]
    assert all(same), 'Optimization changed output bytes'
    assert runs['after']['trace']['simultaneous_compute_cycles'] > 0
    assert (root / 'target_config.snapshot.json').read_bytes() == (baseline / 'target_config.snapshot.json').read_bytes()
    cold_before = runs['before']['timing']['cold_cycles_through_compute']
    cold_after = runs['after']['timing']['cold_cycles_through_compute']
    serialized = json.loads((root / 'serialized_fused/graph_plan.json').read_text())
    graph = json.loads((root / 'graph_plan.json').read_text())
    static_end = lambda g: max(n.get('nominal_end', 0) for n in g['nodes'])
    result = dict(status='passed', output_byte_exact=same, runs=runs,
                  cold_device_saved_cycles=cold_before-cold_after,
                  cold_device_reduction_percent=100*(cold_before-cold_after)/cold_before,
                  overlap_switch_static_saved_cycles=static_end(serialized)-static_end(graph),
                  overlap_switch_control='compiled only; separate small A/B test executes both settings',
                  target_sha256=hashlib.sha256((root/'target_config.snapshot.json').read_bytes()).hexdigest())
    (root / 'fusion_comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
