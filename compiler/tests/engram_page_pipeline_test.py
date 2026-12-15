"""Exercise the real projection -> page statistics dependency with raw macros."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_engram_test import reference
from deepseek_v41_qkv_norm_test import run, trace_times
from deepseek_v41_mhc_test import metric
from deepseek_v41_qkv_reference import project_bf16_activation
from import_hf_decoder_layer import bf16, read_bf16
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from audit_engram_page_pipeline import activity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir', 'target-config', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--mode', choices=('legacy', 'serialized', 'overlap', 'all'), default='all')
    args = p.parse_args()
    root = args.output_dir.resolve(); root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(411118)
    t, d, k = 32, 128, 1024
    activation = bf16(rng.normal(0, .1, (t, k)).astype('f4'))
    weights = rng.integers(0x20, 0x60, (5*d, k), dtype='u1')
    weights |= rng.integers(0, 2, weights.shape, dtype='u1') * 128
    scales = np.full((5*d//32, k//32), 124, dtype='u1')
    x = bf16(rng.normal(0, .3, (t, 4, d)).astype('f4'))
    qw, kw = [bf16(rng.uniform(.6, 1.3, (4, d)).astype('f4')) for _ in range(2)]
    projected = project_bf16_activation(activation, weights, scales)
    expected, expected_gate, _ = reference(x, projected[:, :4*d].reshape(t, 4, d), projected[:, 4*d:], qw, kw)
    env = {k: v for k, v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1', FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='wide', FTLPU_GRAPH_PROGRESS='1')
    exe = lambda group, name: args.build_dir.resolve() / group / (name + '.exe')
    results = {}
    for mode in (('legacy', 'serialized', 'overlap') if args.mode == 'all' else (args.mode,)):
        out = root / mode; out.mkdir(exist_ok=True)
        model = Model(out, quantize_activation=False)
        for name, data, dtype in [('activation', activation, 'bf16'), ('weights', weights, 'f8E4M3FN'),
                                  ('scales', scales, 'f8E8M0FNU'), ('x', x, 'bf16'), ('qw', qw, 'bf16'), ('kw', kw, 'bf16')]:
            model.input(name, data, dtype)
        model.projection('projection', 'activation', 'weights', 'scales', t, 5*d)
        for name, width, start in [('key_flat', 4*d, 0), ('value', d, 4*d)]:
            indices = [row*5*d+start+col for row in range(t) for col in range(width)]
            model.op(name, 'indexed_view', ['projection'], (t, width),
                     'sources=array<i64:'+','.join('0' for _ in indices)+'>,indices=array<i64:'+','.join(map(str, indices))+'>', generic=True)
        model.reshape('key', 'key_flat', (t, 4, d))
        model.types['updated'] = model.ty(x.shape); model.types['gate'] = model.ty((t, 4), 'f32')
        operands = ['x', 'key', 'value', 'qw', 'kw']
        model.ops.append('%updated, %gate = "ftlpu.kernel.engram_gate"(' + ','.join('%'+n for n in operands) +
            ') {epsilon=1.0e-20:f32,clamp_min=1.0e-6:f32,ftlpu.logical_name="engram_gate"} : (' +
            ','.join(model.types[n] for n in operands) + ') -> (' + model.types['updated'] + ',' + model.types['gate'] + ')')
        model.reshape('flat', 'updated', (t, 4*d))
        model.op('columns', 'transpose', ['flat'], (4*d, t), 'permutation=array<i64:1,0>', generic=True)
        model.op('gate_columns', 'transpose', ['gate'], (4, t), 'permutation=array<i64:1,0>', dtype='f32', generic=True)
        model.write(['projection', 'columns', 'gate_columns'])
        source = out/'kernel.mlir'
        attrs = 'ftlpu.native_output_pieces=true,ftlpu.weight_page_rows=128:i64,'
        if mode != 'legacy': attrs += 'ftlpu.projection_page_statistics=true,'
        if mode == 'overlap': attrs += 'ftlpu.projection_consumer_overlap=true,'
        source.write_text(source.read_text().replace('module attributes {', 'module attributes {'+attrs, 1))
        run([exe('compiler', 'ftlpu-compile'), '--input', source, '--input-stage', 'kernel',
             '--target-config', args.target_config.resolve(), '--icu-compression', 'raw-macro', '--output', out/'program.ftlpu'], out/'compile.log', env)
        if mode == 'overlap':
            flags = ['--target-config', args.target_config.resolve(), '--icu-compression', 'raw-macro']
            opt = exe('compiler', 'ftlpu_opt')
            symbolic = out / 'plan.mlir'
            run([opt, '--pipeline', 'ftlpu-kernel-to-plan', '--input', source, '--output', symbolic, *flags],
                out/'plan.log', env)
            plan_text = symbolic.read_text(encoding='utf-8')
            x_read = next(line for line in plan_text.splitlines()
                          if '.page_statistics", input = 0 : i64, kind = "direct_read"' in line)
            ports = re.search(r'distinct_from_inputs = \[([^\]]*)\]', x_read).group(1)
            assert set(map(int, re.findall(r'-?\d+', ports))) == {1, 2, 3}, ports
            k_reads = [line for line in plan_text.splitlines() if '.page_statistics", input = 1 : i64' in line]
            assert k_reads and all('kind = "copy"' in line and 'gather_token_lane_transpose' in line for line in k_reads)
            verify = [opt, '--pipeline', 'ftlpu-verify-plan', '--output', out/'checked.mlir', *flags]
            run([*verify, '--input', symbolic], out/'verify.log', env)
            bad_port = out / 'duplicate_port.mlir'
            bad_port.write_text(plan_text.replace(x_read, x_read.replace('[' + ports + ']', '[1, 2, 2]'), 1),
                                encoding='utf-8')
            duplicate = subprocess.run([*verify, '--input', bad_port], env=env, capture_output=True)
            assert duplicate.returncode and b'invalid independent read port' in duplicate.stderr
            # Keep both live coefficient inputs in the Kernel but drop one
            # from the exported Plan. Replay must reject the incomplete set.
            bad = out / 'missing_coefficient_port.mlir'
            bad.write_text(plan_text.replace(x_read, x_read.replace('[' + ports + ']', '[1, 2]'), 1), encoding='utf-8')
            bind = [opt, '--pipeline', 'ftlpu-plan-to-tensor', '--kernel-input', source, *flags]
            rejected = subprocess.run([*bind, '--input', bad, '--output', out/'invalid.tensor.mlir'],
                                      env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert rejected.returncode and b'omits an independent read port' in rejected.stdout, rejected.stdout[-1024:]
            run([*bind, '--input', symbolic, '--output', out/'bound.tensor.mlir'], out/'bind.log', env)
            run([opt, '--pipeline', 'ftlpu-tensor-to-schedule', '--input', out/'bound.tensor.mlir',
                 '--output', out/'replayed.schedule.mlir', *flags], out/'schedule.log', env)
            run([exe('compiler', 'ftlpu-compile'), '--input-stage', 'schedule', '--input', out/'replayed.schedule.mlir',
                 '--output', out/'replayed.ftlpu', *flags], out/'assemble.log', env)
            assert (out/'replayed.ftlpu').read_bytes() == (out/'program.ftlpu').read_bytes()
        plan = json.loads((out/'graph_plan.json').read_text())
        groups = plan['projection_vector_overlap']
        if mode == 'overlap':
            assert len(groups) == 8 and all(g['status'] == 'enabled' for g in groups), groups
            nodes={n['name']:n for n in plan['nodes']}
            schedule=(out/'decoder_layer.schedule.mlir').read_text()
            drains=[int(m.group(1)) for m in re.finditer(
                r'ftlpu\.schedule\.timeline\s*\{[^}]*?end = (\d+) : i64[^}]*?name = "imem\.drain\.[^"]+"',schedule)]
            assert drains, 'Missing compiler drain boundaries'
            for group in groups:
                page=nodes[group['projection']]
                assert not any(page['nominal_start']<cycle<page['nominal_end'] for cycle in drains),page
        else: assert not groups, groups
        run([exe('runtime', 'compiled_stage_file_runner'), out/'program.ftlpu', out/'inputs.txt',
             out/'actual', out/'runtime.pipeline.csv'], out/'execution.log', env)
        assert np.array_equal(read_bf16(out/'actual.0.bin', projected.shape), projected)
        actual = read_bf16(out/'actual.1.bin', (4*d, t)).T.reshape(x.shape)
        gate = np.fromfile(out/'actual.2.bin', dtype='<f4').reshape(4, t).T
        error, gate_error = metric(actual, expected), metric(gate, expected_gate)
        assert error['finite'] and error['relative_l2'] < .01 and error['cosine'] > .9999, error
        assert gate_error['finite'] and gate_error['max_abs'] < .002, gate_error
        timing = trace_times(out/'runtime.pipeline.csv')
        trace = activity(out/'runtime.pipeline.csv', timing['trace_end_exclusive'])
        assert (trace['mxm_reduction_overlap_cycles'] > 0) == (mode == 'overlap'), trace
        results[mode] = dict(status='passed', output=error, gate=gate_error, timing=timing, trace=trace, overlap=groups)
        (out/'summary.json').write_text(json.dumps(results[mode], indent=2)+'\n')
    if args.mode == 'all':
        for i in range(3):
            assert (root/'serialized'/f'actual.{i}.bin').read_bytes() == (root/'overlap'/f'actual.{i}.bin').read_bytes()
        assert results['overlap']['timing']['cold_cycles_through_compute'] < results['serialized']['timing']['cold_cycles_through_compute']
    (root/'summary.json').write_text(json.dumps(dict(status='passed', runs=results), indent=2)+'\n')


if __name__ == '__main__': main()
