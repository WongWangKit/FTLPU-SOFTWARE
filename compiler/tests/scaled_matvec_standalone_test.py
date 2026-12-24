"""Validate public ScaledMatvec outputs through plain Kernel lowering.

The logical graph planner is deliberately not invoked: all input/output homes
must be final physical allocations made by the native Kernel lowering.
"""
import argparse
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
from qwen3_5_qkv_conv_prefill_test import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('build-dir', 'target-config', 'output-dir'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--compile-only', action='store_true')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    build = args.build_dir.resolve()
    suffix = '.exe' if sys.platform == 'win32' else ''
    executable = lambda area, name: build / area / (name + suffix)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    env = {k: v for k, v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1', FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='wide')
    commands = []

    def run(command, log):
        command = [str(x) for x in command]
        commands.append(command)
        (out / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        with (out / log).open('w') as stream:
            subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    heads, kd, vd = 2, 64, 64
    rng = np.random.default_rng(35261030)
    matrix = rng.normal(0, .2, (heads * vd, kd)).astype('f4')
    scale = np.array([[.125, .25, .375, .8125]], dtype='f4')
    key = bf16(rng.normal(0, .2, (heads, kd)).astype('f4'))
    query = bf16(rng.normal(0, .2, (heads, kd)).astype('f4'))
    value = rng.normal(0, .2, (heads, vd)).astype('f4')
    coefficient = np.array([[.0625, .875, .1875, .6875]], dtype='f4')
    paths = []
    for index, (array, dtype) in enumerate(((matrix, 'f32'), (scale, 'f32'),
            (key, 'bf16'), (value, 'f32'), (coefficient, 'f32'), (query, 'bf16'))):
        path = out / f'input{index}.bin'
        encoded = (array.view('u4') >> 16).astype('<u2') if dtype == 'bf16' else array.astype('<f4')
        encoded.tofile(path)
        paths.append(str(path))
    (out / 'inputs.txt').write_text('\n'.join(paths) + '\n')
    kernel = out / 'kernel.mlir'
    kernel.write_text('''module attributes {ftlpu.sxm_wide = true, ftlpu.vector_bf16_spill = true, ftlpu.vector_fp32_ingress = true, ftlpu.common_barrier_protocol = true} {
  func.func @stage(%s: tensor<128x64xf32>, %d: tensor<1x4xf32>, %k: tensor<2x64xbf16>, %v: tensor<2x64xf32>, %b: tensor<1x4xf32>, %q: tensor<2x64xbf16>) -> (tensor<128x64xf32>, tensor<2x64xf32>, tensor<2x64xf32>, tensor<128x64xf32>, tensor<2x64xf32>) {
    %s1, %p, %delta, %updated, %y = ftlpu.kernel.scaled_matvec %s, %d, %k epilogue(%v, %b, %q) {group_offset = 2 : i64} : (tensor<128x64xf32>, tensor<1x4xf32>, tensor<2x64xbf16>, tensor<2x64xf32>, tensor<1x4xf32>, tensor<2x64xbf16>) -> (tensor<128x64xf32>, tensor<2x64xf32>, tensor<2x64xf32>, tensor<128x64xf32>, tensor<2x64xf32>)
    return %s1, %p, %delta, %updated, %y : tensor<128x64xf32>, tensor<2x64xf32>, tensor<2x64xf32>, tensor<128x64xf32>, tensor<2x64xf32>
  }
}
''')
    result = dict(status='prepared', scope='Standalone plain Kernel ScaledMatvec; two heads, K64/V64, all five public FP32 outputs',
        logical_graph=False, full_fp32_ingress=True, mxm_precision='high BF16 pair of scaled/updated state',
        limit_nrmse=.001, command=[sys.executable, *sys.argv], target_sha256=sha(args.target_config),
        input_sha256=[sha(Path(path)) for path in paths], kernel_sha256=sha(kernel))
    if args.prepare_only:
        (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
        return
    binary = out / 'program.ftlpu'
    run([executable('compiler', 'ftlpu-compile'), '--input', kernel, '--input-stage', 'kernel',
         '--output', binary, '--target-config', args.target_config.resolve(), '--icu-compression',
         'raw-macro', '--mxm-execution', 'ws'], 'compile.log')
    run([executable('runtime', 'ftlpu_binary_inspect'), binary, '--physical-only'], 'bindings.txt')
    bindings = []
    for line in (out / 'bindings.txt').read_text().splitlines():
        if not line.startswith('binary binding '):
            continue
        fields = dict(re.findall(r'(\w+)=([^\s]+)', line))
        if fields['access'] != '1':
            continue
        bindings.append(dict(index=int(fields['index']), name=fields['name'],
            bank=int(fields['bank']), base_row=int(fields['base_row']), rows=int(fields['rows']),
            hemisphere_mask=int(fields['hemisphere_mask']), slices=[int(x) for x in fields['slices'].split(',')]))
    assert len(bindings) == 5, bindings
    overlaps = []
    for i, left in enumerate(bindings):
        for right in bindings[i + 1:]:
            if (left['bank'] == right['bank'] and left['hemisphere_mask'] & right['hemisphere_mask']
                    and set(left['slices']) & set(right['slices'])
                    and max(left['base_row'], right['base_row']) < min(
                        left['base_row'] + left['rows'], right['base_row'] + right['rows'])):
                overlaps.append([left['index'], right['index']])
    result.update(status='compiled_binding_verified', numeric_passed=False, output_bindings=bindings,
        output_home_overlaps=overlaps, program_sha256=sha(binary),
        compiler_sha256=sha(executable('compiler', 'ftlpu-compile')))
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    assert not overlaps, f'Public outputs must coexist for readback: {overlaps}'
    if args.compile_only:
        return
    run([executable('runtime', 'compiled_stage_file_runner'), binary, out / 'inputs.txt',
         out / 'actual', out / 'runtime.pipeline.csv'], 'execution.log')
    run([executable('runtime', 'ftlpu_icu_program_export'), out / 'actual.runtime.ftlpu',
         out / 'runtime_icu_programs', '--pre-execution-dir', out / 'actual.pre_execution',
         '--compute-imem-segments'], 'export.log')
    actual = [np.fromfile(out / f'actual.{i}.bin', '<f4').reshape(shape) for i, shape in enumerate(
        ((heads, vd, kd), (heads, vd), (heads, vd), (heads, vd, kd), (heads, vd)))]
    high_pair = lambda x: (np.asarray(x, dtype='f4').view('u4') & np.uint32(0xffff0000)).view('f4')
    expected = matrix.reshape(heads, vd, kd) * scale[:, 2:2 + heads].reshape(heads, 1, 1)
    product = np.einsum('hvk,hk->hv', high_pair(expected), key)
    delta = (value - actual[1]) * coefficient[:, 2:2 + heads].reshape(heads, 1)
    updated = actual[0] + actual[2][:, :, None] * key[:, None, :]
    readout = np.einsum('hvk,hk->hv', high_pair(actual[3]), query)
    metrics = {name: compare(got, ref) for name, got, ref in zip(
        ('scaled', 'product', 'correction', 'updated', 'readout'), actual,
        (expected, product, delta, updated, readout))}
    passed = all(np.isfinite(got).all() for got in actual) and all(x['nrmse'] < .001 for x in metrics.values())
    result.update(status='passed' if passed else 'failed', numeric_passed=passed, metrics=metrics,
        runner_sha256=sha(executable('runtime', 'compiled_stage_file_runner')),
        actual_program_sha256=sha(out / 'actual.runtime.ftlpu'),
        actual_pipeline=str(out / 'runtime.pipeline.csv'), actual_icu=str(out / 'runtime_icu_programs'))
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    assert passed


if __name__ == '__main__':
    main()
