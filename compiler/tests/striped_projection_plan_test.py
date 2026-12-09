"""Replay a full-K MXM page family which consumes several striped BF16 drains."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from deepseek_v41_qkv_norm_test import run, trace_times
from deepseek_v41_qkv_reference import project_bf16_activation
from deepseek_v41_swa_test import Model
from import_hf_decoder_layer import bf16, read_bf16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('opt', 'compiler', 'runner', 'target-config', 'output-dir'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    opt = args.opt.resolve()
    compiler = args.compiler.resolve()
    flags = ['--target-config', args.target_config.resolve(), '--mxm-execution', 'ws',
             '--icu-compression', 'raw-macro']
    env = {k: v for k, v in os.environ.items() if not k.startswith('FTLPU_')}
    env['FTLPU_FILE_RUNNER_MODEL_SESSION'] = '1'
    model = Model(out, quantize_activation=False)
    rng = np.random.default_rng(31209)
    tokens, k, hidden, columns = 32, 512, 1024, 256
    x = bf16(rng.normal(0, .1, (tokens, k)).astype('f4'))
    source = model.input('x', x)
    expected = []
    for name, n in [('first', hidden), ('second', columns)]:
        weight = rng.integers(0x20, 0x60, (n, x.shape[1]), dtype='u1')
        weight |= rng.integers(0, 2, weight.shape, dtype='u1') * 128
        scale = rng.integers(122, 125, (n//32, x.shape[1]//32), dtype='u1')
        w = model.input(name + '_weight', weight, 'f8E4M3FN')
        s = model.input(name + '_scale', scale, 'f8E8M0FNU')
        source = model.projection(name, source, w, s, tokens, n)
        x = project_bf16_activation(x, weight, scale)
        expected.append(x)
    model.write(['first', 'second'])
    kernel = out/'kernel.mlir'
    kernel.write_text(kernel.read_text().replace('module attributes {',
        'module attributes {ftlpu.native_output_pieces=true,ftlpu.weight_page_rows=128:i64,', 1))
    plan, tensor, schedule = [out/s for s in ('plan.mlir', 'tensor.mlir', 'schedule.mlir')]
    run([opt, '--pipeline', 'ftlpu-kernel-to-plan', '--input', kernel, '--output', plan, *flags], out/'plan.log', env)
    ir = plan.read_text(encoding='utf-8')
    peer = 'peer_copy = "once_per_family"'
    edges = [line for line in ir.splitlines() if line.startswith('  "ftlpu.plan.handoff"') and
             re.search(r'consumer = "second\.page\d+", input = 0 ', line)]
    assert edges and all(peer in edge and 'alternating_channel_words' in edge for edge in edges)
    bad = out/'invalid.mlir'
    bad.write_text(ir.replace(peer, 'peer_copy = "each_page"', 1), encoding='utf-8')
    rejected = subprocess.run([opt, '--pipeline', 'ftlpu-verify-plan', '--input', bad,
        '--output', out/'rejected.mlir', *flags], env=env, capture_output=True)
    assert rejected.returncode and b'one peer replica per page family' in rejected.stderr
    changed, count = re.subn(r'replica_family = \d+ : i64', 'replica_family = 99999 : i64', ir, count=1)
    assert count
    bad.write_text(changed, encoding='utf-8')
    rejected = subprocess.run([opt, '--pipeline', 'ftlpu-plan-to-tensor', '--input', bad, '--kernel-input', kernel,
        '--output', out/'rejected.tensor.mlir', *flags], env=env, capture_output=True)
    assert rejected.returncode and b'replica family' in rejected.stderr
    run([opt, '--pipeline', 'ftlpu-plan-to-tensor', '--input', plan, '--kernel-input', kernel,
         '--output', tensor, *flags], out/'bind.log', env)
    run([opt, '--pipeline', 'ftlpu-tensor-to-schedule', '--input', tensor, '--output', schedule, *flags],
        out/'schedule.log', env)
    program = out/'split.ftlpu'
    run([compiler, '--input-stage', 'schedule', '--input', schedule, '--output', program, *flags], out/'assemble.log', env)
    one = out/'one.ftlpu'
    run([compiler, '--input-stage', 'kernel', '--input', kernel, '--output', one, *flags], out/'one.log', env)
    assert one.read_bytes() == program.read_bytes()
    physical = json.loads((out/'graph_plan.json').read_text())
    pages = [p for n in physical['nodes'] if n['name'].startswith('second')
             for p in n['access_plans'] if p['strategy']=='projection_native_addresses']
    assert len(pages)>1 and pages[0]['copied_vectors']==pages[0]['direct_vectors']==tokens*hidden//32, pages
    assert all(p['replica_reused'] and p['copied_vectors']==0 for p in pages[1:]), pages
    pipeline = out/'runtime.pipeline.csv'
    run([args.runner.resolve(), program, out/'inputs.txt', out/'actual', pipeline],
        out/'runtime.log', env)
    for i, matrix in enumerate(expected):
        np.testing.assert_array_equal(read_bf16(out/f'actual.{i}.bin', matrix.shape), matrix)
    (out/'summary.json').write_text(json.dumps(dict(identical_outputs=len(expected), pages=pages,
        peer_edges=ir.count(peer), timing=trace_times(pipeline)), indent=2))


if __name__ == '__main__':
    main()
