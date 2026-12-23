"""Seeded H3 joint attention and Qwen recurrent subgraphs, with no checkpoint dependencies."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'compiler/tools')]
from native_attention_reference import native_context
from resident_multi_axis_norm_test import native_norm, bf16_bits
from resident_vector_replay import execute_resident_kernel, sha
from native_icu_export_check import check_native_exports
from wan_q_projection_runtime_test import runtime_metrics
from lpu32_trace_utilization import measure_model_compute


def bf(x):
    return (bf16_bits(x).astype('<u4') << 16).view('<f4')


class Kernel:
    def __init__(self, out):
        self.out = out
        self.inputs, self.paths, self.ops = [], [], []

    def arg(self, name, x, dtype):
        path = self.out / (name + '.bin')
        (bf16_bits(x) if dtype == 'bf16' else x.astype('<f4')).tofile(path)
        self.paths.append(path.as_posix())
        t = tensor(x.shape, dtype)
        self.inputs.append(f'%{name}: {t}')
        return f'%{name}', t

    def op(self, name, kind, args, attrs, shape, dtype):
        t = tensor(shape, dtype)
        self.ops.append(f'%{name} = "ftlpu.kernel.{kind}"({join(args,0)}) '
                        f'{{{attrs}}} : ({join(args,1)}) -> {t}')
        return f'%{name}', t

    def finish(self, results):
        types = join(results, 1)
        source = [f'module {{ func.func @forward({", ".join(self.inputs)}) -> ({types}) attributes {{'
                  f'ftlpu.logical_inputs = {json.dumps(self.paths)}, '
                  f'ftlpu.artifact_directory = "{self.out.as_posix()}"}} {{',
                  *self.ops, f'return {join(results,0)} : {types}', '}', '}']
        (self.out / 'kernel.mlir').write_text('\n'.join(source), encoding='utf8')


def tensor(shape, dtype):
    return 'tensor<' + 'x'.join([*map(str, shape), dtype]) + '>'


def join(args, index):
    return ', '.join(v[index] for v in args)


def joint(g, rng, s, word, lanes):
    assert word == 320
    pos = rng.integers(0, 8, size=(s, 3)).astype('f4')
    positions = g.arg('positions', pos, 'f32')
    angles = (pos[:, :, None] / np.power(10000., np.arange(16, dtype='f4') / 16)).reshape(s, 48)
    c, t = bf(np.cos(angles)), bf(np.sin(angles))
    outputs, ref, batch = [], [], []
    for name in ('q', 'k'):
        x = bf(rng.standard_normal((s, 128), dtype='f4'))
        w = rng.uniform(.5, 1.5, 128).astype('f4')
        n = g.op(name+'norm', 'rms_norm', [g.arg(name, x, 'bf16'), g.arg(name+'gain', w, 'f32')],
                 'axis=-1:i64,epsilon=1.0e-5:f32', x.shape, 'f32')
        h = g.op(name+'head', 'reshape', [n], '', (s, 1, 128), 'f32')
        r = g.op(name+'rope', 'multi_axis_rope', [h, positions],
                 'frequencies_per_axis=16:i64,theta=1.0e4:f32', (s, 1, 128), 'bf16')
        outputs.append(r)
        batch.append(g.op(name+'batch', 'reshape', [r], '', (1, s, 1, 128), 'bf16'))
        norm = bf(native_norm(x, w, 1.e-5, word))
        a, b = norm[:, :48], norm[:, 48:96]
        ref.append(bf(np.concatenate([bf(a*c)-bf(b*t), bf(b*c)+bf(a*t), norm[:, 96:]], 1))[:, None])
    v = bf(rng.standard_normal((s, 1, 128), dtype='f4'))
    batch.append(g.arg('v', v[None], 'bf16'))
    outputs.append(g.op('joint', 'flash_attention', batch,
                        f'scale={128**-.5:.9e}:f32,causal=false,query_position=0:i64,operand_precision="bf16_qkp"',
                        (1, s, 1, 128), 'bf16'))
    g.finish(outputs)
    ref.append(native_context(*ref, v, word, lanes))
    return [bf16_bits(a) for a in ref], 2*s*s*128


def recurrent128(g, rng, s, word, lanes):
    return recurrent(g, rng, s, word, lanes, 128)


def chunk32(g, rng, s, word, lanes):
    assert s == 32
    return recurrent(g, rng, s, word, lanes, chunk=True)


def chunk_reference(q, key, value, decay, beta, state):
    # All dot products have the same ordered K recurrence as NVX1.
    def dot(a, b):
        return np.add.accumulate(a[:, :, None]*b[None, :, :], axis=1)[:, -1]

    output = np.empty_like(value)
    for h, matrix in enumerate(state.reshape(2, 32, 32)):
        cols = slice(32*h, 32*(h+1))
        x, k, v = q[:, cols], key[:, cols], value[:, cols]
        b = beta[:, h:h+1]
        r = np.eye(32, dtype='f4')
        for j in range(1,32):
            r[j, :j] = r[j-1, :j]*decay[j, h]
        gamma = np.multiply.accumulate(decay[:, h:h+1])
        lower = dot(k,k.T)*r*b
        rhs = (v-dot(k,matrix)*gamma)*b
        for i in range(31):
            rhs[i+1:] -= rhs[i]*lower[i+1:, i:i+1]
        output[:, cols] = dot(dot(x,k.T)*r, rhs)+dot(x,matrix)*gamma
        matrix[:] = matrix*gamma[-1]+dot(k.T, rhs*r[-1, :, None])
    return [bf16_bits(output), state], 0


def recurrent(g, rng, s, word, lanes, dim=32, chunk=False):
    h, k, v = 2, dim, dim
    q, key, value = (bf(rng.normal(0, .12, (s, h*d)).astype('f4')) for d in (k, k, v))
    decay = rng.uniform(.8, 1, (s, h)).astype('f4')
    beta = rng.uniform(.1, .7, (s, h)).astype('f4')
    state = rng.uniform(-.1, .1, (h*k, v)).astype('f4')
    args = [g.arg(name, x, 'bf16' if i < 3 else 'f32')
            for i, (name, x) in enumerate(zip(('q','k','v','d','b','state'),
                                              (q, key, value, decay, beta, state)))]
    yt, st = args[2][1], args[-1][1]
    g.ops.append(f'%y, %next = "ftlpu.kernel.gated_delta_rule"({join(args,0)}) '
                 f'{{heads={h}:i64,key_dim={k}:i64,value_dim={v}:i64}} : ({join(args,1)}) -> ({yt}, {st})')
    g.finish([('%y', yt), ('%next', st)])
    if chunk:
        path = g.out/'kernel.mlir'
        path.write_text(path.read_text().replace('module {', 'module attributes {ftlpu.gdn_prefill_strategy="chunkwise"} {', 1))
        return chunk_reference(q, key, value, decay, beta, state)
    output = np.empty_like(value)
    for i in range(s):
        for j, a in enumerate(state.reshape(h, k, v)):
            a *= decay[i, j]
            cols = slice(j*v, (j+1)*v)
            keys = key[i, j*k:(j+1)*k, None]
            memory = np.add.accumulate(a*keys, axis=0)[-1]
            a += keys * ((value[i, cols]-memory)*beta[i, j])
            output[i, cols] = np.add.accumulate(a*q[i, j*k:(j+1)*k, None], axis=0)[-1]
    return [bf16_bits(output), state], 0


def attention_core_graph(g, q, k, v, causal=False):
    args = [g.arg(name, data, 'bf16') for name, data in zip(('q','k','v'),(q,k,v))]
    config = ('config={seq_len=32:i64,kv_seq_len=32:i64,actual_kv_len=32:i64,'
              f'query_heads={q.shape[1]//32}:i64,kv_heads={k.shape[1]//32}:i64,'
              f'head_dim=32:i64,position_offset=0:i64,scale=0.125:f32,causal={str(causal).lower()}}}')
    result = g.op('context', 'attention_core', args, config, q.shape, 'bf16')
    g.finish([result])


def gqa(g, rng, s, word, lanes):
    assert s == 32 and word == 32
    q, k, v = [bf(rng.normal(0, .4, (s, dim)).astype('f4')) for dim in (64, 32, 32)]
    attention_core_graph(g, q, k, v, causal=True)
    scores = (q.reshape(s, 2, 32).transpose(1, 0, 2).astype('f8') @ k.T)*.125
    rows, columns = np.triu_indices(s, 1)
    scores[:, rows, columns] = -np.inf
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    result = (weights/weights.sum(axis=-1, keepdims=True)) @ v
    return [result.transpose(1, 0, 2)], 4*s*s*32


def attention(g, rng, s, word, lanes):
    assert s == 32 and word == 32
    q, k, v = [bf(rng.normal(0, .4, (s, 32)).astype('f4')) for _ in range(3)]
    attention_core_graph(g, q, k, v)
    scores = (q.astype('f8') @ k.T)*.125
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return [(weights/weights.sum(axis=1, keepdims=True)) @ v], 2*s*s*32


def core(g, rng, s, word, lanes):
    assert s == 32 and word == 32
    # Each row of V is equal. Finite BF16 probabilities
    # must preserve the value when every logit is zero and S is 32.
    q = np.zeros((32, 32), dtype='f4')
    k = bf(rng.normal(0, .1, q.shape).astype('f4'))
    v = bf(rng.normal(0, .1, (1, 32)).astype('f4')).repeat(s, 0)
    attention_core_graph(g, q, k, v)
    return [bf16_bits(v)], 2*s*s*32


def scaled(g, rng, s, word, lanes):
    assert s == 1
    h = 2
    matrix = rng.normal(0, .2, (h*32, 32)).astype('f4')
    coeff = rng.uniform(.2, .8, (1, 32)).astype('f4')
    key, query = (bf(rng.normal(0, .1, (h, 32)).astype('f4')) for _ in range(2))
    value = rng.normal(0, .3, (h, 32)).astype('f4')
    beta = rng.uniform(.1, .9, (1, 32)).astype('f4')
    args = [g.arg(name, x, 'bf16' if name in ('key', 'query') else 'f32')
            for name, x in zip(('s', 'd', 'key', 'v', 'beta', 'query'),
                               (matrix, coeff, key, value, beta, query))]
    mt, pt = args[0][1], args[3][1]
    results = list(zip(('%scaled','%p','%delta','%update','%read'), (mt,pt,pt,mt,pt)))
    g.ops.append(f'{join(results,0)} = "ftlpu.kernel.scaled_matvec"({join(args,0)}) '
                 f'{{group_offset=2:i64}} : ({join(args,1)}) -> ({join(results,1)})')
    g.finish(results)
    def dot(a, b):
        high = (a.view('u4') & np.uint32(0xffff0000)).view('f4')
        return np.add.accumulate(high*b[:, None, :], axis=2)[:, :, -1]
    scaled = matrix.reshape(h, 32, 32)*coeff[0, 2:4, None, None]
    product = dot(scaled, key)
    delta = (value-product)*beta[0, 2:4, None]
    updated = scaled+key[:, None, :]*delta[:, :, None]
    return [scaled, product, delta, updated, dot(updated, query)], 0


def run(args, out):
    out.mkdir(parents=True, exist_ok=False)
    target = json.loads(args.target_config.read_bytes())
    lanes = target['topology']['lanes_per_tile']
    word = lanes * target['topology']['tiles_per_slice']
    report = dict(command=sys.argv, target=sha(args.target_config), case=args.case,
                  tokens=args.tokens, seed=391, status='failed', checks=[])
    try:
        refs, macs = globals()[args.case](Kernel(out), np.random.default_rng(391), args.tokens, word, lanes)
        execute_resident_kernel(args, out, report)
        timing = report['runtime'] = runtime_metrics(out)
        assert not timing['host_operations']
        report['utilization'] = measure_model_compute(
            out, timing['output_ready_cycle'], target['throughput']['mxms_per_hemisphere'],
            word*word, {args.case: macs}, vxm_slots=target['vxm']['alus'])
        assert check_native_exports(out/'actual.runtime.ftlpu', out/'runtime_icu_programs',
                                    {'NVX1', 'NMX2'} if macs else {'NVX1'})
        for i, expected in enumerate(refs):
            if args.case in ('attention', 'gqa'):
                # Use the existing dense_attention_core_test relative L2 limit.
                actual = (np.fromfile(out/f'actual.{i}.bin', '<u2').astype('<u4') << 16).view('<f4')
                actual = actual.reshape(expected.shape)
                expected.tofile(out/f'reference.{i}.f64')
                error = np.linalg.norm(actual-expected)/np.linalg.norm(expected)
                report['checks'].append(dict(shape=expected.shape, relative_l2=float(error)))
                assert np.isfinite(actual).all() and error < .03, report['checks']
                continue
            actual = np.fromfile(out/f'actual.{i}.bin', expected.dtype).reshape(expected.shape)
            expected.tofile(out/f'expected.{i}.bin')
            bits = f'u{actual.itemsize}'
            changed = np.count_nonzero(actual.view(bits) != expected.view(bits))
            report['checks'].append(dict(shape=expected.shape, changed=int(changed)))
        if args.case not in ('attention', 'gqa'):
            assert all(not row['changed'] for row in report['checks']), report['checks']
        report['status'] = 'passed'
    finally:
        (out/'summary.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir', 'target-config', 'out'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--case', choices=['joint','recurrent','recurrent128','chunk32','core','attention','gqa','scaled'], required=True)
    p.add_argument('--tokens', type=int, required=True)
    args = p.parse_args()
    run(args, args.out.resolve())
