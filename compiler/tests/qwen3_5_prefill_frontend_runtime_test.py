#!/usr/bin/env python3
"""Real Qwen3.5 RMSNorm -> QKV projection -> Conv1D/SiLU in one ICU program."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from import_hf_decoder_layer import bf16
from qwen3_5_weights import load_imported_layer
from qwen3_5_logical_graph import LogicalGraph
from qwen3_5_reference import causal_depthwise_conv1d
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from lpu32_trace_utilization import measure_trace


def metrics(actual, expected):
    a, e = actual.astype(np.float64).ravel(), expected.astype(np.float64).ravel()
    if a.shape != e.shape or not np.isfinite(a).all():
        raise AssertionError('invalid output shape or non-finite arithmetic')
    return dict(nrmse=float(np.linalg.norm(a-e) / max(np.linalg.norm(e), 1e-30)),
                cosine=float(np.dot(a, e) / max(np.linalg.norm(a)*np.linalg.norm(e), 1e-30)),
                max_abs=float(np.max(np.abs(a-e))))



def write_standalone(kernel, directory, x, gamma, weights, packed, scales, config):
    # Logical checkpoint tensors. Packing into physical MEM belongs to the compiler.
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for index, (value, dtype) in enumerate(((x, 'bf16'), (gamma, 'bf16'),
            (packed['in_proj_qkv'].T, 'i8'), (weights.conv1d, 'bf16'))):
        path = directory / f'arg{index}.bin'
        if dtype == 'bf16':
            (bf16(value).view(np.uint32) >> 16).astype('<u2').tofile(path)
        else:
            np.asarray(value, dtype='i1').tofile(path)
        files.append(path.name)
    manifest = directory / 'files.txt'
    manifest.write_text('\n'.join(files) + '\n', encoding='utf-8')
    kernel.write_text(f'''module {{
  func.func @prefill_frontend(%x: tensor<32x1024xbf16>, %gamma: tensor<1024xbf16>,
      %weight: tensor<1024x6144xi8>, %conv_weight: tensor<6144x4xbf16>)
      -> (tensor<32x6144xbf16>, tensor<32x1024xbf16>, tensor<32x6144xbf16>) {{
    %normalized = ftlpu.kernel.rms_norm %x, %gamma {{axis = 1 : i64,
      epsilon = {float(config.rms_norm_eps):.9e} : f32}}
      : (tensor<32x1024xbf16>, tensor<1024xbf16>) -> tensor<32x1024xbf16>
    %projected = "ftlpu.kernel.matmul"(%normalized, %weight) {{m = 32 : i64,
      n = 6144 : i64, k = 1024 : i64, unit = "MXM",
      rhs_scale = {float(scales['in_proj_qkv']):.9e} : f32}}
      : (tensor<32x1024xbf16>, tensor<1024x6144xi8>) -> tensor<32x6144xbf16>
    %mixed = ftlpu.kernel.depthwise_conv1d %projected, %conv_weight
      {{kernel_size = 4 : i64, causal = true, activation = "silu"}}
      : (tensor<32x6144xbf16>, tensor<6144x4xbf16>) -> tensor<32x6144xbf16>
    return %mixed, %normalized, %projected
      : tensor<32x6144xbf16>, tensor<32x1024xbf16>, tensor<32x6144xbf16>
  }}
}}
''', encoding='utf-8')
    return manifest


def build(args, entry, out, x, gamma, weights, packed, scales, config):
    kernel = out / 'frontend.kernel.mlir'
    target = ['--target-config', str(args.target_config.resolve())]
    if entry == 'standalone':
        manifest = write_standalone(kernel, out / 'logical_inputs', x, gamma, weights,
                                    packed, scales, config)
        options = ['--logical-inputs', str(manifest)]
    else:
        graph = LogicalGraph()
        norm = graph.norm('input_norm', x, gamma, config.rms_norm_eps)
        proj = graph.project('in_proj_qkv', norm, packed['in_proj_qkv'], scales['in_proj_qkv'])
        conv = graph.conv(proj, weights.conv1d)
        source = graph.write(out / 'logical_graph', [conv, norm, proj])
        graph_compiler = args.graph_compile or args.compile.with_name(
            'ftlpu-graph-compile' + args.compile.suffix)
        subprocess.run([str(graph_compiler.resolve()), '--input', str(source), '--output',
                        str(kernel), '--emit-kernel', *target], check=True)
        options = []
    if args.projection_conv_overlap is not None:
        source = kernel.read_text(encoding='utf-8')
        annotation = 'true' if args.projection_conv_overlap == 'on' else 'false'
        if not source.startswith('module {'):
            raise AssertionError('unexpected generated kernel module header')
        kernel.write_text(source.replace('module {', 'module attributes {ftlpu.projection_conv_overlap = '
                                         + annotation + '} {', 1), encoding='utf-8')
    subprocess.run([str(args.compile.resolve()), '--input', str(kernel), '--output',
                    str(out / 'frontend.ftlpu'), '--input-stage', 'kernel',
                    '--mxm-execution', 'ws', '--icu-compression', 'raw-macro', *target, *options],
                   check=True)
    plan = json.loads((out / 'lowering_path.json').read_text(encoding='utf-8'))
    if plan.get('memory_planning') != 'whole_graph_tensor_before_schedule':
        raise AssertionError(f'{entry} missed whole-graph memory planning: {plan}')
    for name in ('inputs.txt', 'graph_plan.json', 'decoder_layer.schedule.mlir'):
        if not (out / name).is_file():
            raise AssertionError(f'missing compiler artifact {name}')


def execute(args, out):
    env = os.environ.copy()
    env['FTLPU_FILE_RUNNER_MODEL_SESSION'] = '1'
    env['FTLPU_SESSION_PROGRESS'] = '1'
    for key in ('FTLPU_SESSION_LINK_ONLY', 'FTLPU_SESSION_STOP_CYCLE'):
        env.pop(key, None)
    # The file runner overwrites artifacts as they become available. Remove old
    # outputs first so a short or failed run cannot reuse historical results.
    for name in ('frontend.runtime.ftlpu', 'runtime.pipeline.csv', 'frontend.0.bin',
                 'frontend.1.bin', 'frontend.2.bin', 'utilization.json'):
        (out / name).unlink(missing_ok=True)
    for path in (out / 'frontend.pre_execution').glob('pre_execution_*.ftlpu'):
        path.unlink()
    # The ICU exporter clears its own .imem.bin and .icu.csv before writing.
    with (out / 'execution.log').open('w', encoding='utf-8') as log:
        run = subprocess.run([str(args.runner.resolve()), str(out / 'frontend.ftlpu'),
                            str(out / 'inputs.txt'), str(out / 'frontend'),
                            str(out / 'runtime.pipeline.csv')],
                            env=env, stdout=log, stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError((out / 'execution.log').read_text(encoding='utf-8')[-8000:])
    exporter = args.runner.with_name('ftlpu_icu_program_export' + args.runner.suffix)
    subprocess.run([str(exporter.resolve()), str(out / 'frontend.runtime.ftlpu'),
                    str(out / 'runtime_icu_programs'), '--pre-execution-dir',
                    str(out / 'frontend.pre_execution'), '--compute-imem-segments'], check=True)


def check_frontend_edges(out, plan):
    nodes = plan['nodes']
    norm = nodes[0]['direct_output_layouts'][0]
    projections = [n for n in nodes[1:] if n['native_projections']]
    convs = [n for n in nodes[1:] if not n['native_projections']]
    if not projections or not convs:
        raise AssertionError('incomplete frontend plan')
    operands = {}
    with (out / 'decoder_layer.schedule.mlir').open(encoding='utf-8') as schedule:
        for line in schedule:
            if 'ftlpu.schedule.binding' not in line or 'role = "activation"' not in line:
                continue
            name = re.search(r'name = "([^"]+)\.operand"', line)
            if name:
                operands[name[1]] = dict(
                    bank=int(re.search(r'\bbank = (\d+)', line)[1]),
                    base_row=int(re.search(r'\bbase_row = (\d+)', line)[1]),
                    rows=int(re.search(r'\binstruction_count = (\d+)', line)[1]),
                    slices=[int(s) for s in re.search(r'\bslices = \[([0-9, ]+)\]', line)[1].split(',')],
                    hemisphere=re.search(r'\bhemisphere = "([^"]+)"', line)[1])

    def address(layout, side):
        return (layout['bank'], layout['base_row'], tuple(layout['slices']), side)

    for page in projections:
        consumer = operands[page['name']]
        if (address(consumer, consumer['hemisphere']) != address(norm, norm['hemisphere'])
                or consumer['rows'] != norm['rows']):
            raise AssertionError(f"projection {page['name']} missed the RMSNorm output")
    def coverage(layouts):
        # A Conv wave may consume a subrange of a projection page. Compare
        # boundaries per bank, slices and hemisphere, preserving multiplicity
        # when two successive pages reuse an address.
        delta = Counter()
        for layout, side in layouts:
            bank, first, slices, side = address(layout, side)
            delta[bank, slices, side, first] += 1
            delta[bank, slices, side, first + layout['rows']] -= 1
        return {key:value for key,value in delta.items() if value}

    halves = coverage((page['direct_output_layouts'][0], side)
                      for page in projections for side in ('east', 'west'))
    consumed = coverage((operands[n['name']], operands[n['name']]['hemisphere']) for n in convs)
    if halves != consumed:
        raise AssertionError(f'Conv inputs do not alias native page halves: {halves} / {consumed}')
    return {n['name']:operands[n['name']] for n in projections + convs}


def measure_projection_frontend(out, config, input_shape, output_width):
    target = json.loads(config.read_text(encoding='utf-8'))
    perf, topo = target['throughput'], target['topology']
    usage = measure_trace(out, None, mxms_per_hemisphere=perf['mxms_per_hemisphere'])
    word = topo['tiles_per_slice'] * topo['lanes_per_tile'] * target['mem']['bytes_per_lane']
    peak = perf.get('mxm_rows', word) * perf.get('mxm_columns', word)
    count = sum(k.startswith('MXM.') for k in usage['active'])
    m, k = input_shape
    macs = m * k * output_width
    issued = sum(v for k, v in usage['active'].items() if k.startswith('MXM.'))
    if macs > issued * peak:
        raise AssertionError('logical MAC count exceeds issued MXM capacity')
    for key in ('input_to_output_ready', 'compute_window'):
        window = usage[key]
        window['mxm_useful_mac_utilization'] = macs / (count * peak * window['cycles'])
    ready = usage['input_to_output_ready']['end_cycle_exclusive']
    with (out / 'runtime.pipeline.csv').open(encoding='utf-8-sig', newline='') as stream:
        end = max(int(row['end']) + sum((int(row[d+'_count'])-1)*int(row[d+'_interval'])
                                        for d in ('inner','outer'))
                  for row in csv.DictReader(stream))
    usage.update(mxm_count=count, vxm_control_slots=sum(k.startswith('VXM.') for k in usage['active']),
                 macs_per_mxm_cycle=peak, logical_macs_by_op={'qkv_projection':macs},
                 trace_end_exclusive=end, diagnostic_readback_cycles=end-ready)
    (out / 'utilization.json').write_text(json.dumps(usage, indent=2)+'\n', encoding='utf-8')
    return usage


def validate(out, entry, metadata, reference, target_config):
    log = (out / 'execution.log').read_text(encoding='utf-8')
    stats_line = next(line for line in reversed(log.splitlines()) if line.startswith('cycles='))
    stats = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', stats_line)}
    if stats['outputs'] != len(reference) or stats['host_operations'] or not stats['weight_page_prefetches']:
        raise AssertionError(f'incomplete device execution: {stats_line}')
    outputs, checks = {}, {}
    for i,(name,expected) in enumerate(reference.items()):
        words = np.fromfile(out / f'frontend.{i}.bin', '<u2')
        actual = (words.astype(np.uint32) << 16).view(np.float32).reshape(expected.shape)
        outputs[name] = hashlib.sha256(words.tobytes()).hexdigest()
        checks[name] = metrics(actual, expected)
    passed = all(m['nrmse'] <= .03 and m['cosine'] >= .999 for m in checks.values())
    image = out / 'frontend.runtime.ftlpu'
    pipeline = out / 'runtime.pipeline.csv'
    if not image.stat().st_size or not pipeline.stat().st_size:
        raise AssertionError('missing loaded ICU image or runtime pipeline')
    plan = json.loads((out / 'graph_plan.json').read_text(encoding='utf-8'))
    if plan['linker_mem_transports'] or plan['native_output_archive_copies']:
        raise AssertionError('unexpected intermediate materialization in frontend graph')
    direct_edges = check_frontend_edges(out, plan)
    # Program containers can have different SSA names. Compare the actual iMEM
    # words for each physical queue, including the ingress and paging programs.
    images = sorted((out / 'runtime_icu_programs').glob('*.imem.bin'))
    if not images:
        raise AssertionError('runtime ICU export did not contain physical iMEM images')
    with (out / 'runtime_icu_programs' / 'compute_imem_segments.csv').open(newline='') as stream:
        segments = list(csv.DictReader(stream))
    if (len(segments) != stats['imem_reload_count'] + 1
            or any(row['capacity_checked'] != '1' for row in segments)):
        raise AssertionError('device iMEM reload count differs from capacity-checked segment export')
    imem = hashlib.sha256()
    for path in images:
        imem.update(path.name.encode('utf-8') + b'\0' + hashlib.sha256(path.read_bytes()).digest())
    measure_projection_frontend(out, target_config, reference['input_rmsnorm'].shape,
                                reference['qkv_projection'].shape[1])
    summary = dict(status='passed' if passed else 'failed', entry=entry,
                   model=metadata['checkpoint_provenance']['repo'],
                   revision=metadata['checkpoint_provenance']['revision'],
                   layer=metadata['layer'], seq_len=32, hidden_size=1024, qkv_width=6144,
                   initial_conv_state='zero', operators=['input_rmsnorm', 'qkv_projection',
                                                        'causal_depthwise_conv1d_silu'],
                   projection_format=metadata['projection_format'], program_count=1,
                   target_config=str(target_config.resolve()), raw_macro=True,
                   direct_consumer_inputs=direct_edges,
                   execution_stats=stats, pass_limits=dict(nrmse=.03, cosine=.999),
                   metrics=checks, output_sha256=outputs, pipeline=str(pipeline),
                   imem_images=len(images), compute_imem_segments=len(segments), imem_sha256=imem.hexdigest(),
                   pipeline_sha256=hashlib.sha256(pipeline.read_bytes()).hexdigest(),
                   runtime_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                   utilization='utilization.json')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    if not passed:
        raise AssertionError(f'{entry} frontend numerical validation failed')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('compile', 'runner', 'package', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--opt', type=Path, help=argparse.SUPPRESS)  # Accept older invocations.
    parser.add_argument('--graph-compile', type=Path)
    parser.add_argument('--entry', choices=('both', 'standalone', 'logical'), default='standalone')
    parser.add_argument('--projection-conv-overlap', choices=('on', 'off'),
                        help='override the compiler default for projection/conv overlap')
    parser.add_argument('--target-config', type=Path,
                        default=Path(__file__).resolve().parents[3]/'FTLPU-CMODEL'/'config'/'ftlpu-lpu32.json')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compile-only', action='store_true')
    mode.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    comparison = args.output_dir.resolve() / 'entry_comparison.json'
    if args.entry == 'both':
        comparison.parent.mkdir(parents=True, exist_ok=True)
        comparison.write_text('{"status":"pending"}\n', encoding='utf-8')
    x, weights, packed, scales, config = load_imported_layer(args.package)
    metadata = json.loads((args.package / 'metadata.json').read_text(encoding='utf-8'))
    if metadata['checkpoint_provenance']['repo'] != 'Qwen/Qwen3.5-0.8B' or x.shape != (32,1024) or config.conv_width != 6144:
        raise ValueError('requires the real seq32 Qwen3.5-0.8B layer-0 package')
    gamma = bf16(1 + weights.input_norm)
    if not args.compile_only:
        norm = x / np.sqrt(np.mean(x*x, axis=1, keepdims=True) + config.rms_norm_eps) * gamma
        qkv = norm @ weights.in_proj_qkv.T
        mixed, _ = causal_depthwise_conv1d(qkv, weights.conv1d, np.zeros_like(weights.conv1d))
        reference = dict(conv1d_silu=mixed, input_rmsnorm=norm, qkv_projection=qkv)

    summaries = []
    for entry in (('standalone','logical') if args.entry == 'both' else (args.entry,)):
        out = args.output_dir.resolve()
        if args.entry == 'both':
            out = out / entry
        out.mkdir(parents=True, exist_ok=True)
        (out / 'summary.json').unlink(missing_ok=True)
        if not args.validate_only:
            build(args, entry, out, x, gamma, weights, packed, scales, config)
            if not args.compile_only:
                execute(args, out)
        if not args.compile_only:
            summaries.append(validate(out, entry, metadata, reference, args.target_config))
    if len(summaries) == 2:
        if summaries[0]['output_sha256'] != summaries[1]['output_sha256']:
            raise AssertionError('standalone and logical entry outputs differ')
        if summaries[0]['execution_stats'] != summaries[1]['execution_stats']:
            raise AssertionError('standalone and logical entry execution counters differ')
        for key in ('imem_sha256', 'pipeline_sha256'):
            if summaries[0][key] != summaries[1][key]:
                raise AssertionError(f'standalone and logical entries differ in {key}')
        result = dict(status='passed', scope='Qwen3.5 layer 0 seq32 RMSNorm, QKV projection and Conv1D/SiLU',
                      bit_exact_outputs=list(summaries[0]['output_sha256']),
                      identical_physical_imem=True, identical_runtime_pipeline=True,
                      imem_sha256=summaries[0]['imem_sha256'], pipeline_sha256=summaries[0]['pipeline_sha256'],
                      entries={s['entry']:{'summary':s['entry']+'/summary.json',
                                          'utilization':s['entry']+'/utilization.json'} for s in summaries})
        comparison.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    elif args.entry == 'both' and args.compile_only:
        comparison.write_text('{"status":"compiled","runtime_verified":false}\n', encoding='utf-8')


if __name__ == '__main__':
    main()
