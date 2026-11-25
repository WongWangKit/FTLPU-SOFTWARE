"""Numerical A/B for FP8 projection plus independent Engram coefficient work.

Only logical tensors/reference are constructed here. The compiler chooses
placement, paging and overlap, with the same hardware config in both runs.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_engram_test import reference
from deepseek_v41_qkv_norm_test import run, trace_times
from deepseek_v41_mhc_test import metric
from deepseek_v41_qkv_reference import project_bf16_activation
from import_hf_decoder_layer import bf16, read_bf16


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir', 'target-config', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(172903)
    activation = bf16(rng.normal(0, .1, (32, 64)).astype('f4'))
    weights = rng.integers(0x20, 0x60, (64, 64), dtype='u1')
    weights |= rng.integers(0, 2, weights.shape, dtype='u1') * 128
    scales = np.full((2, 2), 124, dtype='u1')
    x, key = [bf16(rng.normal(0, .3, (32, 4, 32)).astype('f4')) for _ in range(2)]
    value = bf16(rng.normal(0, .2, (32, 32)).astype('f4'))
    qw, kw = [bf16(rng.uniform(.6, 1.3, (4, 32)).astype('f4')) for _ in range(2)]
    projected = project_bf16_activation(activation, weights, scales)
    expected, expected_gate, _ = reference(x, key, value, qw, kw)
    env = {k: v for k, v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1', FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='wide')
    exe = lambda group, name: args.build_dir.resolve() / group / (name + '.exe')
    results = {}
    previous = None
    for enabled in (False, True):
        mode = 'overlap' if enabled else 'serialized'
        out = root / mode
        out.mkdir(exist_ok=True)
        model = Model(out, quantize_activation=False)
        for name, data, dtype in [('activation', activation, 'bf16'), ('weights', weights, 'f8E4M3FN'),
                                  ('scales', scales, 'f8E8M0FNU'), ('x', x, 'bf16'), ('key', key, 'bf16'),
                                  ('value', value, 'bf16'), ('qw', qw, 'bf16'), ('kw', kw, 'bf16')]:
            model.input(name, data, dtype)
        model.projection('projection', 'activation', 'weights', 'scales', 32, 64)
        operands = ['x', 'key', 'value', 'qw', 'kw']
        model.types['updated'] = model.ty(x.shape)
        model.types['gate'] = model.ty((32, 4), 'f32')
        model.ops.append('%updated, %gate = "ftlpu.kernel.engram_gate"(' + ','.join('%' + n for n in operands) +
                         ') {epsilon=1.0e-20:f32,clamp_min=1.0e-6:f32,ftlpu.logical_name="engram_gate"} : (' +
                         ','.join(model.types[n] for n in operands) + ') -> (' + model.types['updated'] + ',' + model.types['gate'] + ')')
        model.reshape('flat', 'updated', (32, 128))
        model.op('columns', 'transpose', ['flat'], (128, 32), 'permutation=array<i64:1,0>', generic=True)
        model.op('gate_columns', 'transpose', ['gate'], (4, 32), 'permutation=array<i64:1,0>', dtype='f32', generic=True)
        model.write(['projection', 'columns', 'gate_columns'])
        source = out / 'kernel.mlir'
        source.write_text(source.read_text().replace('module attributes {',
            'module attributes {ftlpu.native_output_pieces=true,ftlpu.projection_vector_overlap=' + str(enabled).lower() + ',', 1))
        run([exe('compiler', 'ftlpu-compile'), '--input', source, '--input-stage', 'kernel',
             '--target-config', args.target_config.resolve(), '--icu-compression', 'raw-macro', '--output', out / 'program.ftlpu'], out / 'compile.log', env)
        plan = json.loads((out / 'graph_plan.json').read_text())
        overlap = plan['projection_vector_overlap']
        assert bool(overlap) == enabled, overlap
        if enabled:
            assert all(g['status'] == 'enabled' for g in overlap), overlap
            for group in overlap:
                nodes = {n['name']: n for n in plan['nodes']}
                projection = nodes[group['projection']]
                assert any(max(projection['nominal_start'], nodes[v]['nominal_start']) <
                           min(projection['nominal_end'], nodes[v]['nominal_end']) for v in group['vectors'])
        run([exe('runtime', 'compiled_stage_file_runner'), out / 'program.ftlpu', out / 'inputs.txt',
             out / 'actual', out / 'runtime.pipeline.csv'], out / 'execution.log', env)
        assert np.array_equal(read_bf16(out / 'actual.0.bin', projected.shape), projected)
        actual = read_bf16(out / 'actual.1.bin', (128, 32)).T.reshape(x.shape)
        gate = np.fromfile(out / 'actual.2.bin', dtype='<f4').reshape(4, 32).T
        error, gate_error = metric(actual, expected), metric(gate, expected_gate)
        assert error['finite'] and error['relative_l2'] < .01 and error['cosine'] > .9999, error
        assert gate_error['finite'] and gate_error['max_abs'] < .002, gate_error
        outputs = [(out / f'actual.{i}.bin').read_bytes() for i in range(3)]
        if previous is not None:
            assert outputs == previous, 'Overlap changed numerical results'
        previous = outputs
        results[mode] = dict(status='passed', output=error, gate=gate_error,
                             timing=trace_times(out / 'runtime.pipeline.csv'), overlap=overlap)
    (root / 'summary.json').write_text(json.dumps(dict(status='passed', byte_exact_ab=True, runs=results), indent=2) + '\n')


if __name__ == '__main__':
    main()
