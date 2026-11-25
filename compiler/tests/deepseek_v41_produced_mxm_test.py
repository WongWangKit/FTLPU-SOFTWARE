"""A device-produced matrix as an MXM left operand, with a numeric reference.

The compressor emits `latent[16,512]`; the indexer then needs `latent @ wk^T`.
Before this test existed the compiler rejected that graph with
`packed MEM copy requires lane-preserving words`, because the short-M
activation tile repeats its last live row and that repeat is not a 32x32
block transpose. The same graph compiles when `latent` is a graph input, so
this test pins the produced case and checks the numbers, not just the build.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from deepseek_v41_swa_test import Model
from deepseek_v41_compressor_test import reference as compressor_reference
from deepseek_v41_indexer_test import execute
from deepseek_v41_mhc_test import metric
from import_hf_decoder_layer import bf16, read_bf16

TOKENS, HIDDEN, WIDTH, RANK = 32, 5120, 512, 128
GROUPS = TOKENS // 2
LIMITS = dict(relative_l2=.01, cosine=.9999)


def build(model, values):
    model.input('x', values['x'])
    for role in ('wkv', 'wgate', 'norm'):
        model.input(role, values[role])
    for name in ('pending_kv', 'pending_score'):
        model.input(name, values[name], 'f32')
    model.input('wk', values['wk'])
    names = ['latent', 'next_kv', 'next_score', 'kv', 'score', 'pooled']
    shapes = {'latent': (GROUPS, WIDTH), 'next_kv': (1, WIDTH),
              'next_score': (1, WIDTH), 'kv': (TOKENS, WIDTH),
              'score': (TOKENS, WIDTH), 'pooled': (GROUPS, WIDTH)}
    types = ['bf16', 'f32', 'f32', 'f32', 'f32', 'f32']
    for name, dtype in zip(names, types):
        model.types[name] = model.ty(shapes[name], dtype)
    args = ['x', 'wkv', 'wgate', 'norm', 'pending_kv', 'pending_score']
    model.ops.append(
        ', '.join('%' + n for n in names)
        + ' = "ftlpu.kernel.csa_compressor"('
        + ','.join('%' + n for n in args)
        + ') {start_pos=0:i64,epsilon=1.000000e-20:f32,'
        + 'ftlpu.logical_name="compressor"} : ('
        + ','.join(model.types[n] for n in args) + ') -> ('
        + ','.join(model.types[n] for n in names) + ')')
    # wk is stored [rank, width]; the MXM right operand wants [k, n].
    wt = model.op('wk_t', 'transpose', ['wk'], (WIDTH, RANK),
                  'permutation=array<i64:1,0>', generic=True)
    model.op('k_raw', 'matmul', ['latent', wt], (GROUPS, RANK),
             f'm={GROUPS}:i64,n={RANK}:i64,k={WIDTH}:i64,unit="MXM",'
             'rhs_scale=1.0:f32,mxm_precision="bf16"', generic=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--target-config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'target_config.json'
    target.write_bytes(args.target_config.read_bytes())

    rng = np.random.default_rng(7)
    values = dict(
        x=bf16(rng.normal(0, .3, (TOKENS, HIDDEN)).astype('f4')),
        wkv=bf16(rng.normal(0, .02, (WIDTH, HIDDEN)).astype('f4')),
        wgate=bf16(rng.normal(0, .02, (WIDTH, HIDDEN)).astype('f4')),
        norm=bf16(np.ones(WIDTH, 'f4')),
        wk=bf16(rng.normal(0, .02, (RANK, WIDTH)).astype('f4')),
        pending_kv=np.zeros((1, WIDTH), 'f4'),
        pending_score=np.zeros((1, WIDTH), 'f4'),
    )

    model = Model(out, quantize_activation=False)
    build(model, values)
    if args.prepare_only:
        model.write(['k_raw'])
        print(model.folder / 'kernel.mlir')
        return 0

    reference = compressor_reference(values['x'], values['wkv'], values['wgate'],
                                     values['norm'], 0,
                                     [values['pending_kv'], values['pending_score']])
    gold = {'k_raw': bf16(reference['latent'].astype('f4')
                          @ values['wk'].astype('f4').T)}
    np.save(out / 'latent.reference.npy', reference['latent'])

    args.target_config = target
    record, actual = execute(args, model, ['k_raw'], gold, {'k_raw': 'bf16'},
                             'layer2 Indexer key projection from the Compressor latent: '
                             'device-produced 16-row MXM left operand',
                             dict(tokens=TOKENS, candidates=GROUPS, k=WIDTH,
                                  rank=RANK, limits=LIMITS))
    result = metric(actual['k_raw'], gold['k_raw'])
    record['local_metric'] = result
    record['status'] = 'passed'
    (out / 'summary.json').write_text(json.dumps(record, indent=2) + '\n')
    assert result['finite'], result
    assert result['relative_l2'] < LIMITS['relative_l2'], result
    assert result['cosine'] > LIMITS['cosine'], result
    print('k_raw relative_l2=%.6f%% cosine=%.9f' % (result['relative_l2'] * 100,
                                                    result['cosine']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
