"""Report measured B32 decode cycles, utilization and continuity for accepted short-context runs."""
import argparse
import csv
import json
from pathlib import Path

from lpu32_trace_utilization import measure
from summarize_encoder_idle import PEAK_MAC, stage_matrices


def read(path):
    return json.loads(path.read_bytes())


def inspect_step(folder):
    run = read(folder / 'summary.json')
    assert run['status'] == 'passed' and run['raw_macro'] and run['batch'] == 32
    requests = run['request_moe_input']
    assert len(requests) == 32 and all(r['finite'] for r in requests)
    worst_error = max(r['relative_l2'] for r in requests)
    worst_cosine = min(r['cosine'] for r in requests)
    assert worst_error < run['limits']['relative_l2'] and worst_cosine > run['limits']['cosine']
    trace = folder / 'runtime.pipeline.csv'
    assert trace.stat().st_size > 0
    usage = measure(folder)
    (folder / 'fu_utilization.json').write_text(json.dumps(usage, indent=2) + '\n')
    timing = run['timing']
    assert timing['cold_cycles_through_compute'] == usage['period_cycles']
    if 'icu' in run:
        stages = {stage: Path(path).parent for stage, path in run['icu'].items()}
        last = next(reversed(stages))
        ready = run['stage_intervals'][last][0] + usage['stages'][last]['period_cycles']
    else:
        stages = {'program': folder}
        ready = usage['period_cycles']
    mapped = 0
    excess_index_macs = 0
    for stage, directory in stages.items():
        assert any((directory / 'runtime_icu_programs').glob('*.icu.csv'))
        index_scores = []
        for _, kind, m, n, k in stage_matrices(directory):
            mapped += m * n * k
            if stage == 'indexer' and kind == 'indexer_scores':
                index_scores.append((m,n,k))
        if index_scores:
            # Each request consumes its own key at an appended position. A
            # lowered batch-by-batch score matrix contains unused off-diagonals.
            m, _, k = index_scores[0]
            assert all((a, c) == (m, k) for a, _, c in index_scores)
            visible = read(stages['core'] / 'summary.json')['selected_rows_per_request']
            global_rows = visible - run['next_position']
            assert 0 < global_rows == run.get('valid_global_rows', global_rows)
            excess_index_macs = m * k * (sum(n for _, n, _ in index_scores) - global_rows)
            assert excess_index_macs >= 0
    logical = mapped - excess_index_macs
    net = usage['compute_window']
    return dict(layer=run['layer'], position=run.get('position', run.get('prior_position')),
                stages=len(stages), requests=len(requests), worst_relative_l2=worst_error,
                worst_cosine=worst_cosine, input_to_final_ready=ready,
                cold_excl_diagnostic=usage['period_cycles'], diagnostic_readback=timing['diagnostic_readback_cycles'],
                net_compute_window=net['cycles'], mxm_compute_net=net['mxm'], vxm_useful_net=net['vxm'],
                mxm_compute_end_to_end=usage['mxm']*usage['period_cycles']/ready,
                vxm_useful_end_to_end=usage['vxm']*usage['period_cycles']/ready,
                mapped_graph_mac=mapped, logical_mac=logical, logical_mac_end_to_end=logical/(PEAK_MAC*ready),
                pipeline=str(trace), acceptance=str(folder/'summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [inspect_step(folder.resolve()) for folder in args.folders]
    with args.output.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
