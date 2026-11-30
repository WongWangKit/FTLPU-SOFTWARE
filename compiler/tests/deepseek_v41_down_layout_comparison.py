"""Compare two verified indexed Down slots from the runtime trace and loaded ICU programs."""
import argparse
import csv
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def measure(slot):
    result = load(slot / 'summary.json')
    if result['status'] != 'passed':
        raise ValueError(f'Unverified slot: {slot}')
    nodes = {n['name']: n for n in load(slot / 'consumer/graph_plan.json')['nodes']}
    boundaries = {
        'swiglu_to_weighted': (nodes['swiglu']['nominal_end'], nodes['weighted']['nominal_start']),
        'weighted_to_down': (nodes['weighted']['nominal_end'], nodes['down.page0']['nominal_start']),
    }
    sxm = {name: {} for name in boundaries}
    actual = {'E': {}, 'W': {}}
    stalls = []
    with (slot / 'runtime.pipeline.csv').open(newline='') as trace:
        for row in csv.DictReader(trace):
            resource = row['resource']
            if resource == 'ICU.PageReadyWait':
                stalls.append(int(row['start']))
            if resource in ('SXM.E.Transpose', 'SXM.W.Transpose'):
                side = resource.split('.')[1]
                # A wide FIFO transpose launch is one command per tile.
                if int(row['inner_count']) * int(row['outer_count']) != 1:
                    raise ValueError('Unexpected aggregated SXM runtime issue')
                cycle = int(row['start'])
                actual[side][cycle] = actual[side].get(cycle, 0) + 1
    ingress = result['timing']['initial_ingress_cycles']
    for side, seen in actual.items():
        expected = {}
        counts = dict.fromkeys(boundaries, 0)
        with (slot / 'runtime_icu_programs' / f'sxm_transpose_{side}.icu.csv').open(newline='') as f:
            for row in csv.DictReader(line for line in f if not line.startswith('#')):
                if row['phase'] != 'execution' or row['opcode'] != 'SXM_TRANSPOSE_MACRO':
                    continue
                cycle, count = int(row['start_cycle']), int(row['expanded_fu_issues'])
                interval = next((name for name, (lo, hi) in boundaries.items() if lo <= cycle < hi), None)
                if interval is None or count != 1 or any(s < ingress + cycle for s in stalls):
                    raise ValueError('SXM issue outside the unstalled conversion intervals')
                counts[interval] += count
                expected[ingress + cycle] = expected.get(ingress + cycle, 0) + count
        if expected != seen:
            raise ValueError(f'Loaded ICU instructions disagree with actual SXM {side} issues')
        for name, count in counts.items():
            sxm[name][side] = count
    return {'expert': result['expert'], 'slot': result['slot'], 'timing': result['timing'],
            'compute_window': load(slot / 'fu_utilization.json')['compute_window'],
            'transpose_tile_launches': sxm, 'indexed_weight_bytes': result['indexed_weight_bytes'],
            'index_events': result['index_events'], 'weighted_relative_l2': result['weighted_relative_l2'],
            'down_relative_l2': result['down_relative_l2']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('optimized', type=Path)
    args = parser.parse_args()
    before, after = (measure(path) for path in (args.baseline, args.optimized))
    for key in ('expert', 'slot', 'indexed_weight_bytes', 'index_events'):
        if before[key] != after[key]:
            raise ValueError(f'Runs disagree on {key}')
    for filename in ('gate.bin', 'up.bin', 'route_weight.bin', 'w.bin', 's.bin'):
        if (args.baseline/'consumer'/filename).read_bytes() != (args.optimized/'consumer'/filename).read_bytes():
            raise ValueError(f'Input differs: {filename}')
    counts = {}
    for i, name in enumerate(('weighted', 'down')):
        fname = f'actual.{i}.bin'
        data = (args.optimized/fname).read_bytes()
        if data != (args.baseline/fname).read_bytes():
            raise ValueError(f'BF16 output differs: {name}')
        counts[name] = len(data) // 2
    if any(sum(per_side.values()) for per_side in after['transpose_tile_launches'].values()):
        raise ValueError('Unexpected boundary transpose in optimized Down')
    output = {'status': 'passed', 'baseline': before, 'optimized': after, 'bit_exact_bf16_outputs': counts}
    (args.optimized/'layout_comparison.json').write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
