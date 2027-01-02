"""Exercise the existing Qwen2.5-1.5B W8A16 fixtures with the native ModelSession runner."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from device_target import sxm_architecture
from qwen3_native_cache_test import bf16 as round_bf16, bf16_bits, native_rms, ordered_native_gemm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from model_evidence import icu

KERNELS = ROOT / 'compiler/examples/qwen2_5_1_5b_decoder_layer'
ROLES = ('input', 'input_layernorm', 'query', 'key', 'value', 'output', 'query_bias',
         'key_bias', 'value_bias', 'post_attention_layernorm', 'gate', 'up', 'down')
WEIGHTS = ('query', 'key', 'value', 'output', 'gate', 'up', 'down')


def run(folder, name, cmd, env=None):
    print(folder, name, flush=True)
    with (folder / (name + '.log')).open('w', encoding='utf-8') as log:
        print(subprocess.list2cmdline(list(map(str, cmd))), file=log, flush=True)
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, env=env)


def inputs(folder, kernel):
    fixture = folder / 'fixture'
    scales = np.fromfile(fixture / 'quant_scales.f32.bin', '<f4')
    embedded = np.array(re.findall(r'rhs_scale = ([^ ]+)', kernel.read_text()), dtype='<f4')
    if len(scales) != 7 or not np.array_equal(embedded, scales):
        raise ValueError('compiled projection scales must match all seven fixture weights')
    files = [fixture / (role + ('.i8.bin' if role in WEIGHTS else '.bf16.bin')) for role in ROLES]
    (folder / 'inputs.txt').write_text(''.join(str(path.resolve(strict=True)) + '\n' for path in files))


def bf16(raw):
    return (raw.astype('<u4') << 16).view('<f4')


def compare(actual, expected, count, *, hidden=False):
    """Match the point and aggregate limits of compiled_qwen_real_decoder_layer_runtime_test."""
    if actual.size != count or expected.size != count:
        raise ValueError(f'expected {count} BF16 values, got {actual.size} and {expected.size}')
    y, ref = bf16(actual), bf16(expected)
    error = np.abs(y - ref)
    if not np.isfinite(error).all():
        raise ValueError('nonfinite result or reference')
    differences = int((error > .25 + .05 * np.abs(ref)).sum())
    mae = float(error.mean(dtype=np.float64))
    maximum = float(error.max())
    p99 = float(np.sort(error)[int(.99 * (count - 1))])
    if hidden and not y.any():
        raise ValueError('all-zero hidden output')
    if differences/count > .001 or (hidden and p99 > .5) or mae > .075 or maximum > 32:
        raise ValueError(f'numerical mismatch {differences}/{count}, MAE {mae}, p99 {p99}, max {maximum}')
    return dict(values=count, mismatches=differences, max_error=maximum, mae=mae, p99=p99,
                bit_mismatches=int((actual != expected).sum()),
                nrmse=float(np.linalg.norm(error) / max(np.linalg.norm(ref), 1.e-30)))


def native_cache(fixture, decode):
    """Model only the newly written KV words from this invocation's inputs."""
    def read(role):
        return bf16(np.fromfile(fixture / f'{role}.bf16.bin', '<u2'))

    rows, past = (1, 32) if decode else (32, 0)
    x = read('input').reshape(rows, 1536)
    z = native_rms(x, read('input_layernorm').reshape(1536))
    scales = np.fromfile(fixture / 'quant_scales.f32.bin', '<f4').reshape(len(WEIGHTS))

    def project(role):
        w = np.fromfile(fixture / f'{role}.i8.bin', 'i1').reshape(1536, 256)
        dequantized = round_bf16(w.astype(np.float32) * scales[WEIGHTS.index(role)])
        linear = round_bf16(ordered_native_gemm(z, dequantized, 32, 8))
        return round_bf16(linear + read(role + '_bias').reshape(256))

    # native_attention.inc stores BiasAdd in BF16 before RoPE. Its two FP32
    # products are added/subtracted before narrowing each rotated component.
    k = project('key').reshape(rows, 2, 128)
    frequency = np.float32(1e6) ** (np.arange(64, dtype=np.float32) / 64)
    positions = np.arange(past, past + rows, dtype=np.float32)[:, None, None]
    angles = positions * (np.float32(1) / frequency)
    cos, sin = round_bf16(np.cos(angles)), round_bf16(np.sin(angles))
    a, b = np.split(k, 2, axis=-1)
    rotated = np.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)
    return dict(key=bf16_bits(rotated).ravel(), value=bf16_bits(project('value')).ravel())


def verify(folder, prefix):
    decode = prefix is not None
    fixture = folder / 'fixture'
    metrics = compare(np.fromfile(folder/'result.0.bin', '<u2'), np.fromfile(fixture/'golden.bf16.bin', '<u2'),
                      (1 if decode else 32) * 1536, hidden=True)
    native = native_cache(fixture, decode)
    states = {}
    for name in ('key', 'value'):
        suffix = f'.state.kv.{name}.bin'
        state = np.frombuffer((folder/('result' + suffix)).read_bytes(), '<u2')
        golden = np.fromfile(fixture/f'golden.{name}.bf16.bin', '<u2')
        live = (33 if decode else 32) * 256
        # Both state tensors start zeroed. RoPE(K) and AppendV write only the
        # current positions, so even a subnormal or signed zero is a tail change.
        tail_nonzero = int(np.count_nonzero(state[live:]))
        if state.size != 256*256 or golden.size != live or tail_nonzero:
            raise ValueError(f'invalid {name} capacity, live length or nonzero tail')
        start = 32*256 if decode else 0
        current = compare(state[start:live], golden[start:], live-start)
        mismatches = int(np.count_nonzero(state[start:live] != native[name]))
        if mismatches:
            raise ValueError(f'{name} native BF16 mismatch in {mismatches}/{live-start} new words')
        current.update(native_bit_mismatches=mismatches, tail_nonzero_words=tail_nonzero)
        if decode:
            old = np.frombuffer(Path(str(prefix) + suffix).read_bytes(), '<u2')
            if old.size != state.size or not np.array_equal(state[:start], old[:start]):
                raise ValueError(f'mutated {name} prefix')
            current['prefix'] = dict(tokens=32, byte_mismatches=0)
        states[name + '_cache'] = current
    return metrics, states


def report(folder, prefix, exporter, arch):
    log = (folder/'run.log').read_text(encoding='utf8')
    meta = json.loads((folder/'device.ftlpu.resource_plan.json').read_bytes())
    epochs = int(meta['native_blocks'])
    required = ('host_operations=0', 'state_page_ins=2', 'state_page_outs=2',
                f'execution_epochs={epochs}', f'sxm_architecture={arch}')
    if not epochs or meta['strategy'] != 'native_attention' or not set(required) <= set(log.split()):
        raise ValueError(f'missing runtime evidence for {required}')
    metrics, states = verify(folder, prefix)
    summary = dict(status='passed', suite='decode' if prefix else 'prefill', metrics=metrics,
                   program_sha256=hashlib.sha256((folder/'device.ftlpu').read_bytes()).hexdigest(),
                   state_metrics=states, sxm_architecture=arch, host_operations=0, execution_epochs=epochs)
    if exporter:
        image = folder/'result.runtime.ftlpu'
        if not image.is_file() or not (folder/'pipeline.csv').stat().st_size:
            raise ValueError('missing linked program or runtime trace')
        with (folder/'export.log').open('w', encoding='utf8') as output:
            for index in range(epochs):
                dst = folder/'icu'/str(index)
                subprocess.run([exporter, image, dst, '--native-block', str(index)],
                               stdout=output, stderr=subprocess.STDOUT, check=True)
                icu(dst/'index.csv')
    (folder/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


def execute(args, folder, prefix=None):
    folder.mkdir(parents=True, exist_ok=True)
    target = args.target_config
    arch = sxm_architecture(target)
    for name in ('summary.json', 'pipeline.csv', 'device.ftlpu', 'device.ftlpu.resource_plan.json',
                 'result.runtime.ftlpu', 'result.0.bin', 'result.state.kv.key.bin', 'result.state.kv.value.bin'):
        (folder/name).unlink(missing_ok=True)
    decode = prefix is not None
    mode = 'decode' if decode else 'prefill'
    kernel = KERNELS / ('decoder_layer_' + mode + ('1' if decode else '32') + '.kernel.mlir')
    fixture = Path(__file__).with_name(f'qwen2_5_1_5b_{mode}_cmodel_fixture.py')
    run(folder, 'fixture', [sys.executable, '-B', fixture, '--output-dir', folder/'fixture',
                            *(['--past-len','32','--capacity','256'] if decode else [])])
    inputs(folder, kernel)
    image = folder / 'device.ftlpu'
    cmd = [args.compile, '--input', kernel, '--target-config', target,
           '--weight-bank', '1', '--mxm-execution', 'ws', '--icu-compression', 'raw-macro',
           '--kv-cache-capacity', '256', '--projection-rope-overlap', args.projection_rope_overlap]
    if decode:
        cmd += ['--decode-past-len', '32', '--decode-current-len', '1']
    run(folder, 'compile', [*cmd, '--verify-icu-issues', '--output', image])
    data = image.read_bytes()
    if b'NMX2' not in data or b'NVX3' not in data:
        raise ValueError('missing native MXM or VXM executable')
    if args.suite == 'both':
        plan, replay = folder/'plan.mlir', folder/'replay.ftlpu'
        run(folder, 'plan', [*cmd, '--emit-plan', '--output', plan])
        if 'ftlpu.plan.nmx2_attention' not in plan.read_text(encoding='utf-8'):
            raise ValueError('missing native attention Plan')
        run(folder, 'replay', [*cmd, '--input-plan', plan, '--output', replay])
        if replay.read_bytes() != data:
            raise ValueError('saved Plan differs from the executed program')
    env = os.environ.copy()
    for key in tuple(env):
        if key.startswith('FTLPU_FILE_RUNNER_') or key.startswith('FTLPU_SESSION_'):
            del env[key]
    env['FTLPU_FILE_RUNNER_MODEL_SESSION'] = '1'
    env['FTLPU_FILE_RUNNER_SXM_ARCHITECTURE'] = arch
    env['FTLPU_SESSION_BENCHMARK'] = '1'
    env['FTLPU_SESSION_PROGRESS'] = '1'
    if decode:
        env['FTLPU_FILE_RUNNER_KV_PREFIX'] = str(prefix)
    run(folder, 'run', [args.runner, image, folder/'inputs.txt',
                        folder/'result', *([] if args.no_pipeline else [folder/'pipeline.csv'])], env)
    report(folder, prefix, args.exporter, arch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for option in ('compile', 'runner', 'target-config', 'out'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--suite', choices=('prefill', 'decode', 'both'), default='both')
    parser.add_argument('--projection-rope-overlap', choices=('off', 'on'), default='off')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--exporter', type=Path)
    group.add_argument('--no-pipeline', action='store_true')
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.suite == 'prefill':
        execute(args, args.out)
    else:
        paired = args.suite == 'both'
        pre = args.out/('prefill' if paired else 'prefix')
        execute(args, pre)
        execute(args, args.out/'decode' if paired else args.out, pre/'result')
