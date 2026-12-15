"""Layer zero SWA decode, from BF16 attention input through output projection."""
import argparse
import csv
import os
import re
import sys
from collections import Counter
from runpy import run_path
from deepseek_v41_attention_input_test import metrics, check_icu_export
from deepseek_v41_qkv_norm_test import run, trace_times
import hashlib
import json
from pathlib import Path
import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_qkv_reference import REVISION, project_bf16_activation, project_grouped_bf16_activation, rope
from deepseek_v41_layer_swa import build_swa
from import_hf_decoder_layer import bf16, read_bf16


def prepare(args):
    out = args.output_dir.resolve()
    out.mkdir(exist_ok=True, parents=True)
    t = args.batch
    position = 128
    eps = 1.e-20
    model = Model(out, quantize_activation=False)
    meta = json.loads((args.weights / 'provenance.json').read_text())
    assert meta['revision'] == REVISION and meta['layer'] == 0
    gold = {}
    values = {}

    def parameter(role):
        if role in values:
            return values[role]
        e = meta['tensors'][role]
        path = (args.weights / e['file']).resolve()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == e['sha256']
        dtype = {'BF16': 'bf16', 'F32': 'f32', 'F8_E4M3': 'f8E4M3FN', 'F8_E8M0': 'f8E8M0FNU'}[e['dtype']]
        model.types[role] = model.ty(e['shape'], dtype)
        model.args.append('%' + role + ':' + model.types[role])
        model.files.append(path.as_posix())
        values[role] = (read_bf16(path, e['shape']) if dtype == 'bf16' else
                        np.fromfile(path, '<f4' if dtype == 'f32' else 'u1').reshape(e['shape']))
        return values[role]

    x = bf16(np.random.default_rng(411309).normal(0, .3, (t, 5120)).astype('f4'))
    if args.only_rope:
        data = x.reshape(-1)[:t*512].reshape(t,1,512)
        inverse = args.only_rope == 'inverse'
        model.input('kv_head', data)
        result = model.rotary('kv_rope', 'kv_head', 1, inverse, position, position_stride=0)
        model.write([result], vxm_output_each=True, vxm_rne_boundaries=True, native_output_pieces=True)
        np.save(out / 'gold.npy', np.concatenate([
            rope(row[None], 64, 10000, inverse=inverse, position=position) for row in data]))
        return
    if args.only_q_a:
        # Unit regression. No host-computed activation feeds the full graph.
        model.input('x', x)
        w = parameter('attn_wq_a')
        scales = parameter('attn_wq_a_scale')
        model.projection('q_a', 'x', 'attn_wq_a', 'attn_wq_a_scale', t, w.shape[0])
        model.write(['q_a'], vxm_output_each=True, vxm_rne_boundaries=True,
                    native_output_pieces=True)
        np.save(out / 'gold.npy', project_bf16_activation(x, w, scales))
        return
    model.input('attention_input', x)
    seed = np.load(args.seed).reshape(-1, 512)[:128]
    prior = bf16(np.stack([np.roll(seed, i, axis=0) for i in range(t)], axis=1))


    def normalize(name, source, reference, role):
        gamma = parameter(role)
        model.op(name, 'rms_norm', [source, role], reference.shape,
                 f'axis=1:i64,epsilon={eps:.9e}:f32')
        v = reference.astype('f8')
        g = bf16((v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + eps) * gamma).astype('f4'))
        gold[name] = g
        return g

    norm = normalize('attention_rmsnorm', 'attention_input', x, 'attn_norm')
    if args.through == 'input-norm':
        model.write(['attention_rmsnorm'], vxm_output_each=True, vxm_rne_boundaries=True,
                    native_output_pieces=True)
        np.save(out / 'gold.npy', norm)
        return

    def project(name, source, reference, role, groups=1):
        w, s = parameter(role), parameter(role + '_scale')
        model.projection(name, source, role, role + '_scale', t, w.shape[0], groups=groups)
        g = (project_grouped_bf16_activation(reference, w, s, groups) if groups > 1
             else project_bf16_activation(reference, w, s))
        gold[name] = g
        return g

    qa = project('q_a', 'attention_rmsnorm', norm, 'attn_wq_a')
    if args.through == 'q-a':
        model.write(['q_a'], vxm_output_each=True, vxm_rne_boundaries=True,
                    native_output_pieces=True)
        np.save(out / 'gold.npy', qa)
        return
    kv = project('kv_raw', 'attention_rmsnorm', norm, 'attn_wkv')
    qn = normalize('q_norm', 'q_a', qa, 'attn_q_norm')
    kn = normalize('kv_norm', 'kv_raw', kv, 'attn_kv_norm')
    qb = project('q_b', 'q_norm', qn, 'attn_wq_b')
    flat, iref, kref = build_swa(model, qb, kn, parameter, gold, prior, position)
    oa = project('o_a', flat, iref, 'attn_wo_a', 8)
    ob = project('o_b', 'o_a', oa, 'attn_wo_b')
    model.input('position', np.full((1, t), position, 'f4'), 'f32')
    model.op('next_position', 'vector_alu', ['position', 'position'], (1, t),
             'kind="add",reduce=false,use_immediate=true,immediate=1.0:f32', 'f32')
    gold['next_position'] = np.full((1,t), position + 1, 'f4')
    gold['new_kv'] = kref
    model.reshape('context', 'swa', (t, 32768))
    names = ['o_b', 'updated_cache', 'next_position', 'new_kv', 'context']
    model.write(names, vxm_output_each=True, vxm_rne_boundaries=True, native_output_pieces=True)
    for name in names:
        np.save(out / (name + '.expected.npy'), gold[name])


def logical_macs(batch, only_q_a):
    if only_q_a:
        return batch * 5120 * 1280
    # Q_A + KV, Q_B, windowed QK + PV, grouped O_A, O_B.
    return batch * (5120*(1280+512) + 1280*32768 + 2*64*512*128 + 4096*8192 + 8192*5120)


def inspect_schedule(tasks):
    """Classify the generated operations without treating estimates as runtime."""
    native, legacy = Counter(), Counter()
    first = None
    path = tasks / 'decoder_layer.schedule.mlir'
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if 'ftlpu.schedule.vxm ' in line:
                opcode = re.search(r'opcode = "([^"]+)"', line)
                legacy[opcode[1] if opcode else 'other'] += 1
                cycle = re.search(r'\bcycle = (\d+)', line)
                if cycle:
                    first = min(first, int(cycle[1])) if first is not None else int(cycle[1])
            elif 'ftlpu.schedule.native_' in line:
                name = re.search(r'ftlpu\.schedule\.(native_\w+)', line)
                if name:
                    native[name[1]] += 1
    return dict(native_domains=dict(native), legacy_vxm_domains=dict(legacy),
                first_legacy_vxm_cycle=first)


def utilization(out, batch, config, only_q_a=False, *, norm_only=False):
    """Count only the union of page waits with both compute fabrics idle."""
    timing = trace_times(out / 'runtime.pipeline.csv')
    target = json.loads(config.read_text())
    units = target['topology']['hemispheres'] * target['throughput']['mxms_per_hemisphere']
    slots = target['vxm']['alus']
    lanes = target['topology']['tiles_per_slice'] * target['topology']['lanes_per_tile']
    cycles = timing['trace_end_exclusive']
    invoked = np.zeros(cycles, bool)
    waiting = np.zeros_like(invoked)
    active = np.zeros_like(invoked)
    intervals = []
    busy = arithmetic = 0
    with (out / 'runtime.pipeline.csv').open(newline='') as stream:
        for r in csv.DictReader(stream):
            resource = r['resource']
            mxm = resource.startswith('MXM.') and resource.endswith('.Compute')
            vxm = bool(re.fullmatch(r'VXM\.C\d+', resource) and 'native arithmetic' in r['detail'])
            if mxm or vxm:
                mask = active
            elif resource == 'ICU.PageReadyWait':
                mask = waiting
            elif resource == 'Session.Invocation':
                mask = invoked
            else:
                continue
            a, b = int(r['start']), int(r['end'])
            n, m, skip = (int(r[k]) for k in ('inner_count', 'outer_count', 'skip_first'))
            stride, outer = int(r['inner_interval']), int(r['outer_interval'])
            cost = (b-a) * (n*m-skip)
            if mxm:
                busy += cost
            if vxm:
                arithmetic += cost
            if mask is invoked:
                assert n*m == 1
                intervals.append((a, b))
            for i in range(m):
                start = a + i * outer
                j = skip if i == 0 else 0
                if stride == b-a or n == 1:
                    mask[start+j*stride:start+(n-1)*stride+b-a] = True
                elif b-a == 1 and stride:
                    mask[start+j*stride:start+n*stride:stride] = True
                else:
                    for k in range(j, n):
                        mask[start+k*stride:start+k*stride+b-a] = True
    intervals.sort()
    assert not (active & ~invoked).any()
    idle = int((invoked & waiting & ~active).sum())
    total = int(invoked.sum())
    cold = timing['cold_cycles_through_compute']
    macs = 0 if norm_only else logical_macs(batch, only_q_a)
    # These aligned shapes need no padding. Do not credit repeated or
    # missing projection/attention tiles as useful compute.
    if busy * lanes * lanes != macs:
        raise ValueError(f'MXM tile coverage mismatch: {busy} compute slots for {macs} logical MACs')
    timing.update(invocations=intervals, invocation_cycles=total, idle_page_wait=idle,
                  between_tasks=intervals[-1][1]-intervals[0][0]-total)
    result = dict(mxm_units=units, vxm_slots=slots, logical_macs=macs,
                  mxm_busy_slot_cycles=busy, vxm_busy_slot_cycles=arithmetic)
    for key, duration in [('cold', cold), ('net', total-idle)]:
        result[key] = dict(cycles=duration, mxm=busy/(units*duration),
                           effective_mac=macs/(units*lanes*lanes*duration),
                           vxm=arithmetic/(slots*duration))
    return timing, result


def check_projection_issues(out, tasks, util):
    """Cross-check the native ICU streams against the observed runtime."""
    intervals, issues, cycles = Counter(), Counter(), Counter()
    for index in range(len(tasks)):
        program = out / f'task{index}' / 'runtime_icu_programs' / 'native_mxm_runs.csv'
        previous = {}
        with program.open(newline='') as f:
            for row in csv.DictReader(f):
                unit, start = int(row['unit']), int(row['start'])
                issues[row['stream']] += 1
                if row['stream'] != 'compute':
                    continue
                if unit in previous:
                    intervals[start - previous[unit]] += 1
                previous[unit] = start
                cycles[unit] += int(row['count'])
    assert len(cycles) == util['mxm_units'] and sum(cycles.values()) == util['mxm_busy_slot_cycles']
    assert all(issues[k] == issues['compute'] > 0 for k in ('parameter', 'load', 'dequant', 'backend'))
    return dict(stream_runs=dict(issues), compute_cycles=dict(cycles),
                within_task_compute_intervals=dict(intervals))


def check_outputs(out, t):
    names = ['o_b', 'updated_cache', 'next_position', 'new_kv', 'context']
    gold = {n: np.load(out / (n + '.expected.npy')) for n in names}
    actual = {}
    for i, n in enumerate(names):
        path = out / f'output{i}.bin'
        actual[n] = (np.fromfile(path, '<f4').reshape(gold[n].shape) if n == 'next_position'
                     else read_bf16(path, gold[n].shape))
    ring = actual['updated_cache'].reshape(128,t,512)
    expected = gold['updated_cache'].reshape(128,t,512)
    stats = {n: metrics(actual[n], gold[n]) for n in ('o_b', 'new_kv', 'context')}
    stats['requests'] = [metrics(a,b) for a,b in zip(actual['o_b'], gold['o_b'])]
    stats['unchanged_mismatches'] = int(np.count_nonzero(ring[1:].view('u4') != expected[1:].view('u4')))
    stats['new_mismatches'] = int(np.count_nonzero(ring[0].view('u4') != actual['new_kv'].view('u4')))
    stats['position_mismatches'] = int(np.count_nonzero(actual['next_position'] != gold['next_position']))
    stats['passed'] = (not any(stats[n] for n in ('unchanged_mismatches', 'new_mismatches', 'position_mismatches'))
                       and all(m['finite'] and m['relative_l2'] < .01 and m['cosine'] > .9999
                               for m in [stats['o_b'], stats['new_kv'], stats['context'], *stats['requests']]))
    return stats

def evaluate(args):
    out, build = args.output_dir.resolve(), args.build_dir.resolve()
    out.mkdir(exist_ok=True, parents=True)
    tasks, replay = out / 'tasks', out / 'replay'
    config = args.target_config.resolve()
    env = {k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1', FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='fifo')
    compiler = args.compiler or build / 'compiler/ftlpu-compile.exe'
    command = [compiler, '--input', out/'kernel.mlir', '--input-stage', 'kernel', '--target-config',
               config, '--require-resolved-handoffs', '--icu-compression', 'raw-macro']
    plan = out / 'symbolic.plan.mlir'
    summary = out / 'summary.json'
    report = dict(scope='Layer 0 SWA decode, attention RMSNorm through O_B, excludes mHC and FFN',
                  batch=args.batch, position=128, q_len=1, window=128, layer=0, revision=REVISION,
                  inputs='Seeded synthetic BF16 X, rotated prefill reference KV histories, equal positions',
                  precision='BF16 activation and KV, block FP8 weights dequantized to BF16, FP32 accumulation',
                  command=sys.argv, raw_macro=True, status='preparing')
    if args.only_rope:
        report.update(scope='Single head partial RoPE ' + args.only_rope, inputs='Synthetic BF16 [B,1,512]',
                      window=None, precision='BF16 input/output, FP32 coefficients, products and sum')
    elif args.only_q_a:
        report.update(scope='Standalone layer 0 Q_A projection', inputs='Synthetic BF16 X',
                      position=None, window=None)
    elif args.through:
        report.update(scope='Layer 0 attention input RMSNorm' +
                      (' through Q_A' if args.through=='q-a' else ''),
                      inputs='Synthetic BF16 X', position=None, window=None)
    def save(status):
        report['status'] = status
        summary.write_text(json.dumps(report, indent=2) + '\n')
    if args.stage in ('all', 'prepare', 'compile'):
        save('preparing')
        prepare(args)
        if args.stage == 'prepare':
            return
    if args.stage in ('all', 'compile'):
        save('compiling')
        run([*command, '--emit-plan', '--output', plan], out / 'plan.log', env)
        run([*command, '--input-plan', plan, '--emit-device-tasks', '--device-task-inputs',
             tasks/'inputs.txt', '--output', tasks/'manifest.json'], out/'full.log', env)
    if (tasks/'decoder_layer.schedule.mlir').is_file():
        report['schedule_diagnostic'] = inspect_schedule(tasks)
    if args.stage == 'compile':
        save('compiled')
        return
    if args.stage != 'verify':
        save('executing')
        run([args.runner or build/'runtime/resident_stage_pair_runner.exe', '--package', tasks/'model.ftlpum',
             tasks/'inputs.txt', out], out/'tasks_run.log', env)
    manifest = json.loads((tasks/'manifest.json').read_text())
    report['tasks'] = manifest
    log = (out/'tasks_run.log').read_text()
    completed = [row for row in log.splitlines() if row.startswith('completed task ')]
    assert len(completed) == len(manifest)
    for i,row in enumerate(completed):
        counters = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', row)}
        assert not counters['host_operations'] and not counters['device_copies']
        assert i == len(completed)-1 or not counters['host_downloads']
        task = out / f'task{i}'
        programs = task / 'runtime_icu_programs'
        run([build/'runtime/ftlpu_icu_program_export.exe', task/'actual.runtime.ftlpu', programs,
             '--pre-execution-dir', task/'actual.pre_execution', '--compute-imem-segments'],
            task/'export.log', env)
        check_icu_export(programs, require_mxm=args.only_q_a)
    if args.only_q_a or args.through or args.only_rope:
        reference = np.load(out / 'gold.npy')
        actual = read_bf16(out / 'output0.bin', reference.shape)
        result = metrics(actual, reference)
        result['passed'] = result['finite'] and result['relative_l2'] < .01 and result['cosine'] > .9999
        if args.only_rope:
            tail = metrics(actual[...,448:], reference[...,448:])
            result['rotary_channels'] = tail
            result['unchanged_mismatches'] = int(np.count_nonzero(
                actual[...,:448].view('u4') != reference[...,:448].view('u4')))
            result['passed'] &= (result['unchanged_mismatches']==0 and tail['finite'] and
                                 tail['relative_l2'] < .01 and tail['cosine'] > .9999)
        report['outputs'] = result
    else:
        report['outputs'] = check_outputs(out, args.batch)
    report['timing'], report['utilization'] = utilization(
        out, args.batch, config, args.only_q_a or args.through=='q-a',
        norm_only=args.through=='input-norm' or bool(args.only_rope))
    if (args.through or args.only_rope) and not report['utilization']['vxm_busy_slot_cycles']:
        raise ValueError('Expected native VXM arithmetic')
    if args.only_q_a or args.through=='q-a':
        report['native_issues'] = check_projection_issues(out, manifest, report['utilization'])
    tools = Path(__file__).resolve().parents[2] / 'tools'
    render = run_path(str(tools / 'run_dense_pipelines.py'))['embedded_viewer']
    render(tools / 'pipeline_viewer', out / 'runtime.pipeline.csv', out / 'pipeline.html', out.name)
    save('checking_replay')
    run([*command, '--emit-device-tasks', '--output', replay/'manifest.json'], out/'oneshot.log', env)
    for name in ['graph_plan.json','manifest.json',*[m['image'] for m in manifest]]:
        assert (tasks/name).read_bytes() == (replay/name).read_bytes(), name
    report['identical_plan_replay'] = True
    # Prefixes diagnose numerical and hardware support. Only the full
    # graph and the isolated projection have an MXM acceptance target.
    report['performance_passed'] = (None if args.through or args.only_rope else
                                    report['utilization']['net']['effective_mac'] >= .80)
    save('passed' if report['outputs']['passed'] and report['performance_passed'] is not False
         else 'below_threshold')
    assert report['status'] == 'passed', summary



if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=int, choices=[32,64], required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--weights', type=Path, default=Path('results/deepseek_v41_flash_layer0_pre_moe_prefill/weights'))
    p.add_argument('--seed', type=Path, default=Path('results/deepseek_v41_flash_layer0_attention_mhc_prefill_seq160/kv_rope_out.expected.npy'))
    p.add_argument('--stage', choices=['all','prepare','compile','execute','verify'], default='all')
    p.add_argument('--build-dir', type=Path, default=Path('build-ftlpu-vs2026-direct'))
    p.add_argument('--compiler', type=Path)
    p.add_argument('--runner', type=Path)
    scope = p.add_mutually_exclusive_group()
    scope.add_argument('--only-q-a', action='store_true', help='Isolated native FP8 projection regression')
    scope.add_argument('--only-rope', choices=['forward','inverse'], help='Single head, equal decode positions')
    scope.add_argument('--through', choices=['input-norm','q-a'], help='Run a prefix from the raw BF16 input')
    p.add_argument('--target-config', type=Path, default=Path('results/deepseek_v41_flash_layer0_attention_mhc_prefill/target_config.json'))
    args = p.parse_args()
    try:
        evaluate(args)
    except Exception as exc:
        summary = args.output_dir / 'summary.json'
        if summary.exists():
            report = json.loads(summary.read_text())
            if report['status'] in ('preparing', 'compiling', 'executing', 'checking_replay'):
                report.update(failed_stage=report['status'], status='failed', error=str(exc))
                summary.write_text(json.dumps(report, indent=2) + '\n')
        raise
