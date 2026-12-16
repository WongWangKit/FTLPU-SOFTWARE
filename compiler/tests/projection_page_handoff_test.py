"""Compare adjacent B32 FP8 projections with independent and shared page clocks."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from deepseek_v41_indexer_test import execute
from deepseek_v41_swa_test import Model
from deepseek_v41_qkv_reference import project_bf16_activation
from import_hf_decoder_layer import bf16


def check_page_timing(graph):
    starts = {n['name']: n.get('schedule_origin', n.get('nominal_start')) for n in graph['nodes']}
    for selection in graph['strategy_selections']:
        if selection.get('selected') != 'bandwidth_fp8_weight_pages':
            continue
        pages = selection['estimated_pages']
        for i, page in enumerate(pages):
            predicted = page['ready'] - page['earliest_launch']
            assert page['transfer_lower_bound'] <= predicted <= page['transfer_guard_cycles']
            if not i:
                continue
            # The symbolic clock includes dynamic DDR stalls. The emitted
            # schedule contains only the physical, stall-free issue interval.
            prev = pages[i - 1]
            interval = (page['consumer_demand'] - max(prev['ready'], prev['consumer_demand'])
                        - page.get('task_launch_cycles', 0))
            name = selection['node']
            actual = starts[f'{name}.page{i}'] - starts[f'{name}.page{i - 1}']
            assert interval == actual == prev['compute_cycles'] + prev['page_gap_cycles'], (
                name, i, interval, actual)


def check_task_boundaries(plan, k, widths):
    """Check one native WS projection against the per-MXM instruction budget."""
    # One N64 group uses two hemispheres. Each local K32 tile needs
    # Load, Parameter, Dequant, Compute and Backend in the same image.
    max_runs = 4096  # ftlpu::kMxmProgramMaxRuns
    timeline, = re.findall(r'estimated_pages = \[([^\]]+)\]', plan)
    pages = [{key: int(value) for key, value in re.findall(r'(\w+) = (\d+) : i64', event)}
             for event in re.findall(r'\{([^}]*)\}', timeline)]
    assert [p['columns'] for p in pages] == widths
    used = tasks = 0
    for i, page in enumerate(pages):
        columns = page['columns']
        assert columns > 0 and columns % 64 == 0 and k % 32 == 0
        runs = (k // 32) * (columns // 64) * 5
        assert page['mxm_runs'] == runs <= max_runs, (i, page)
        restart = used + runs > max_runs
        start = i == 0 or restart
        assert page['task_start'] == int(start), (i, page)
        assert (page['task_launch_cycles'] > 0) == restart, (i, page)
        wait = max(0, page['ready'] - page['consumer_demand'])
        assert page['task_wait'] == (wait if start else 0), (i, page)
        if restart:
            assert page['earliest_launch'] >= pages[i-1]['output_ready'], (i, pages[i-1], page)
        used = runs if start else used + runs
        tasks += int(start)
    assert tasks > 1, 'The projection must cross at least one native MXM image boundary'
    print('Native projection tasks', tasks, 'pages', len(pages))


def check_plan(args, model, shapes):
    """Exercise the current planner independently of packet encoding."""
    model.write([name for name, _, _ in shapes])
    compiler = args.build_dir.resolve() / 'compiler' / ('ftlpu-compile.exe' if os.name == 'nt' else 'ftlpu-compile')
    choices = {}
    for policy in ('default', 'capacity', 'bandwidth-local', 'bandwidth'):
        folder = model.folder / policy
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / 'plan.mlir'
        options = [] if policy == 'default' else ['--projection-paging', policy]
        subprocess.run([compiler, '--input', model.folder / 'kernel.mlir', '--input-stage', 'kernel',
                        '--target-config', args.target_config, *options, '--icu-compression', 'raw-macro',
                        '--emit-plan', '--output', target], check=True)
        plan = target.read_text()
        assert ('projection_handoff =' in plan) == (policy == 'bandwidth' and len(shapes) > 1)
        if policy in ('default', 'capacity'):
            assert 'estimated_pages =' not in plan and 'page_widths =' not in plan
            choices[policy] = re.findall(r'columns_per_page = (\d+) : i64', plan)
            assert len(choices[policy]) == len(shapes)
            continue
        widths = re.findall(r'page_widths = array<i64: ([0-9, ]+)>', plan)
        choices[policy] = [[int(v) for v in row.split(',')] for row in widths]
        assert [sum(row) for row in choices[policy]] == [n for _, _, n in shapes]
        if policy == 'bandwidth' and len(shapes) == 1:
            check_task_boundaries(plan, shapes[0][1], choices[policy][0])
    assert choices['default'] == choices['capacity']
    print('Plan IR only (no device execution)', choices)
    return choices['bandwidth'] != choices['bandwidth-local']


def check_pair(args, root, shapes):
    outputs = {}
    widths = {}
    for policy in ('bandwidth-local', 'bandwidth'):
        folder = root / ('plan-only' if args.plan_only else policy)
        folder.mkdir(parents=True, exist_ok=True)
        model = Model(folder, False)
        rng = np.random.default_rng(13211)
        gold = {}
        for name, k, n in shapes:
            x = bf16(rng.normal(0, .2, (32, k)).astype('f4'))
            w = rng.integers(0x20, 0x48, (n, k), dtype='u1')
            w |= rng.integers(0, 2, w.shape, dtype='u1') * 128
            scale = rng.integers(122, 127, (n//32, k//32), dtype='u1')
            model.projection(name, model.input(name+'_x', x),
                             model.input(name+'_w', w, 'f8E4M3FN'),
                             model.input(name+'_s', scale, 'f8E8M0FNU'), 32, n)
            if not args.plan_only:
                gold[name] = project_bf16_activation(x, w, scale)
        if args.plan_only:
            return check_plan(args, model, shapes)
        args.projection_paging = policy
        metadata = {'logical_macs_by_op': {name: 32*k*n for name,k,n in shapes}} if args.device_tasks else None
        report, actual = execute(args, model, list(gold), gold, dict.fromkeys(gold, 'bf16'),
                                 'Adjacent B32 projections, seeded FP8 weights', metadata, export_columns=False)
        for name in gold:
            assert report['metrics'][name]['relative_l2'] < .01, report['metrics'][name]
            if policy == 'bandwidth-local':
                outputs[name] = actual[name]
            else:
                np.testing.assert_array_equal(outputs[name].view('u4'), actual[name].view('u4'))
        graph = json.loads((folder / 'graph_plan.json').read_text())
        if args.device_tasks:
            from deepseek_v41_layer2_qkv_test import write_projection_page_trace
            write_projection_page_trace(folder, graph, report)
        check_page_timing(graph)
        widths[policy] = {p['node']: [e['columns'] for e in p['estimated_pages']]
                          for p in graph['strategy_selections'] if 'estimated_pages' in p}
        plan = (folder / 'plan.mlir').read_text()
        assert ('projection_handoff =' in plan) == (policy == 'bandwidth')
        if policy == 'bandwidth':
            handoff = re.search(r'projection_handoff = \{([^}]*)\}', plan)
            assert handoff
            costs = {k: int(v) for k, v in re.findall(r'(\w+) = (\d+) : i64', handoff[1])}
            changed = widths['bandwidth'] != widths['bandwidth-local']
            assert costs['serialized_boundary_after'] <= costs['serialized_boundary_before']
            assert costs['selected_cycles'] <= costs['independent_widths_cycles']
            assert changed == (costs['selected_cycles'] < costs['independent_widths_cycles'])
            report['handoff'] = costs
        report['status'] = 'passed'
        (folder / 'summary.json').write_text(json.dumps(report, indent=2))
    print(widths)
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device-tasks', action='store_true',
                        help='Execute the native task package with the matching runner')
    parser.add_argument('--plan-only', action='store_true',
                        help='Check Plan IR only. Does not encode or execute raw macros.')
    parser.add_argument('--schedule-backend-dir', type=Path, help='Matched Schedule encoder and runtime build')
    parser.add_argument('--plan-compiler-dir', type=Path, help='Compiler producing Plan IR before physical binding')
    for name in ('build-dir', 'target-config', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.device_tasks and (args.plan_only or args.schedule_backend_dir or args.plan_compiler_dir):
        parser.error('--device-tasks cannot be combined with --plan-only or Plan/Schedule replay')
    if args.plan_only and (args.schedule_backend_dir or args.plan_compiler_dir):
        parser.error('--plan-only uses the compiler in --build-dir and does not replay a schedule')
    root = args.output_dir.resolve()
    # With the shorter native drain the original pair can tie. Retain that
    # numerical regression and require a real handoff on asymmetric K sweeps.
    check_pair(args, root, [('left', 2048, 512), ('right', 4096, 2048)])
    changed = check_pair(args, root / 'asymmetric', [('left', 1024, 512), ('right', 4096, 512)])
    assert changed, 'The asymmetric K pair must exercise a different page boundary'
    if args.plan_only:
        config = json.loads(args.target_config.read_text(encoding='utf-8-sig'))
        topology = config['topology']
        if (config['throughput']['mxms_per_hemisphere'] == 1 and topology['hemispheres'] == 2
                and topology['tiles_per_slice'] == 4 and topology['lanes_per_tile'] == 8):
            check_pair(args, root / 'task-capacity', [('sweep', 1280, 4096)])


if __name__ == '__main__':
    main()
