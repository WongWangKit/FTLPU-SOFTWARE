"""Audit recorded Engram page pipelining; does not generate device schedules."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def activity(path, cycles):
    masks = {name: np.zeros(cycles, dtype=bool) for name in ('mxm', 'vxm', 'reduction')}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            resource, opcode = row['resource'], row['detail'].split()[0]
            names = []
            if resource.startswith('MXM.') and resource.endswith('.Compute'):
                names.append('mxm')
            if resource.startswith('VXM.') and opcode != 'bypass':
                names.append('vxm')
            if resource in ('VXM.C3', 'VXM.C11') and opcode == 'add' and 'chain_depth=4' in row['detail']:
                names.append('reduction')
            if not names:
                continue
            assert row['induction'] == 'none', 'Unsupported runtime time induction'
            start, end = int(row['start']), int(row['end'])
            inner, outer = int(row['inner_count']), int(row['outer_count'])
            for j in range(outer):
                for i in range(inner):
                    if j * inner + i < int(row['skip_first']):
                        continue
                    offset = j * int(row['outer_interval']) + i * int(row['inner_interval'])
                    assert 0 <= start + offset <= end + offset <= cycles
                    for name in names:
                        masks[name][start + offset:end + offset] = True
    result = {name + '_active_cycles': int(mask.sum()) for name, mask in masks.items()}
    for name in ('vxm', 'reduction'):
        indices = np.flatnonzero(masks['mxm'] & masks[name])
        result['mxm_' + name + '_overlap_cycles'] = int(indices.size)
        result['mxm_' + name + '_overlap_range'] = [int(indices[0]), int(indices[-1]) + 1] if indices.size else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.result_dir.resolve()
    baseline = root / 'baseline_independent_overlap'
    runs = {}
    for name, folder in (('independent_coefficients', baseline), ('page_consumers', root)):
        summary = json.loads((folder / 'summary.json').read_text())
        assert summary['status'] == 'passed', summary['status']
        graph = json.loads((folder / 'graph_plan.json').read_text())
        index = folder / ('icu_index.csv' if folder == baseline else 'runtime_icu_programs/index.csv')
        with index.open(newline='') as stream:
            queues = list(csv.DictReader(stream))
        runs[name] = dict(timing=summary['timing'], runtime=summary['runtime'], metrics=summary['metrics'],
            icu={key: sum(int(q[key]) for q in queues) for key in ('coarse_instructions', 'imem_words', 'expanded_fu_issues')},
            trace=activity(folder / 'runtime.pipeline.csv', summary['timing']['trace_end_exclusive']),
            input_reused_pages=sum(n.get('projection_input_reused', False) for n in graph['nodes']),
            overlap_groups=graph['projection_vector_overlap'])
    before, after = runs.values()
    assert all(g['status'] == 'enabled' for g in after['overlap_groups'])
    assert len(after['overlap_groups']) == 64
    assert after['trace']['mxm_reduction_overlap_cycles'] > 0
    assert (root/'actual.2.bin').read_bytes() == (baseline/'actual.2.bin').read_bytes(), 'Projection changed'
    assert (root/'target_config.snapshot.json').read_bytes() == (baseline/'target_config.snapshot.json').read_bytes()
    saved = before['timing']['cold_cycles_through_compute'] - after['timing']['cold_cycles_through_compute']
    assert saved > 0, 'No full execution improvement'
    serialized = json.loads((root/'serialized_page_statistics/graph_plan.json').read_text())
    overlapped = json.loads((root/'graph_plan.json').read_text())
    nodes = {n['name']: n for n in overlapped['nodes']}
    contained = 0
    for group in after['overlap_groups']:
        projection = nodes[group['projection']]
        for name in group['vectors']:
            consumer = nodes[name]
            assert projection['nominal_start'] <= consumer['nominal_start']
            assert consumer['nominal_end'] <= projection['nominal_end']
            contained += 1
    static_end = lambda graph: max(n.get('nominal_end', 0) for n in graph['nodes'])
    # These fingerprints include the compiler executable, target and kernel.
    manifests = [json.loads((folder/'compile_manifest.json').read_text()) for folder in (root, root/'serialized_page_statistics')]
    common = set(manifests[0]) & set(manifests[1])
    assert all(manifests[0][key] == manifests[1][key] for key in common)
    result = dict(status='passed', runs=runs, cold_device_saved_cycles=saved,
        cold_device_reduction_percent=100*saved/before['timing']['cold_cycles_through_compute'],
        output_bytes_equal_to_baseline=[(root/f'actual.{i}.bin').read_bytes() == (baseline/f'actual.{i}.bin').read_bytes() for i in range(3)],
        precision_note='Page partial sums and their final sum remain FP32; reduction order differs from whole-hidden baseline.',
        complete_statistics_domains_inside_projection_envelope=contained,
        same_compiler_control=dict(scope='Full-size compile-only control; runtime A/B is covered by the small regression',
            serialized_page_end=static_end(serialized), overlapped_page_end=static_end(overlapped),
            saved_static_cycles=static_end(serialized)-static_end(overlapped)),
        target_sha256=hashlib.sha256((root/'target_config.snapshot.json').read_bytes()).hexdigest())
    (root/'page_pipeline_comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'runs'}, indent=2))


if __name__ == '__main__':
    main()
