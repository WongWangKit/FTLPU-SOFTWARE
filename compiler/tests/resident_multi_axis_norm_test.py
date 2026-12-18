"""Replay H3 MAX head normalization + multi-axis RoPE or visual input normalization."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from native_icu_export_check import check_native_exports
from resident_vector_replay import execute_resident_kernel, sha
from wan_q_projection_runtime_test import runtime_metrics

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'compiler/tools')]
from import_hf_decoder_layer import bf16_bits
from lpu32_trace_utilization import measure_model_compute
from wan_hardware_reference import channel_sum, normalized

H3 = ROOT / 'results/minimax_h3_fl2va_lpu_max'


# Independent arithmetic reference for CModel kernels/native.hpp (bank 2)
# and vxm/native_datapath.hpp (FP32 reciprocal_or_rsqrt).
def native_rsqrt(value):
    """Independent FP32 reference for positive normal RMS arguments on NVX1."""
    if not np.all(np.isfinite(value) & (value >= np.finfo(np.float32).tiny)):
        raise ValueError('RMS reference expects positive normal FP32 arguments')
    mantissa, exponent = np.frexp(value.astype(np.float64))
    exponent -= 1
    mantissa *= 2
    parity = np.exp2(exponent & 1)
    base = np.floor(mantissa * 32) / 32
    # Native bank 2 uses 32 rows per exponent parity. The stored positive
    # coefficients round half up. The interpolator rounds ties to even.
    slope = np.floor(16384 / (np.sqrt(parity) * base * np.sqrt(base)) + .5)
    intercept = np.floor(32768 / np.sqrt(parity * base) + .5)
    y = (np.rint(intercept - slope * (mantissa - base)) / 32768).astype('f4')
    # Hardware rounds y*y first. Its Q55 correction has enough fractional
    # bits for the exact product of the two normalized FP32 operands.
    correction = (1.5 - .5 * (mantissa * parity) * (y * y)).astype('f4')
    return np.ldexp(y * correction, -(exponent // 2))


def native_norm(x, gain, eps, lanes):
    variance = channel_sum(x*x, lanes) * np.float32(1 / x.shape[-1]) + np.float32(eps)
    seed = native_rsqrt(variance)
    inverse = seed * (np.float32(1.5) - np.float32(.5) * ((variance * seed) * seed))
    return (x * gain) * inverse


def describe(fixture, visual):
    if visual:
        files = [fixture / 'embedding.bf16', fixture / 'visual.norm1.weight.f32']
        x = (np.fromfile(files[0], '<u2').astype('<u4') << 16).view('<f4').reshape(320, 2048)
        gain = np.fromfile(files[1], '<f4').reshape(2048)
        expected = [bf16_bits(native_norm(x, gain, 1.e-5, 320))]
        inputs = ['320x2048xbf16', '2048xf32']
        ops = ['%0 = ftlpu.kernel.rms_norm %arg0, %arg1 {axis = -1 : i64, epsilon = 1.0e-5 : f32, '
               'ftlpu.logical_name = "visual.norm1", ftlpu.logical_region = 0 : i64} : '
               '(tensor<320x2048xbf16>, tensor<2048xf32>) -> tensor<320x2048xbf16>']
        return files, inputs, ops, ['%0'], '320x2048xbf16', expected
    baseline = json.loads((fixture / 'summary.json').read_bytes())
    if (baseline['status'] != 'passed' or baseline['layer'] != 0 or baseline['tokens'] != 8
            or baseline['heads'] != 1 or baseline['head_dim'] != 128):
        raise ValueError('Expected the accepted H3 layer-0 S8 head fixture')
    files = [fixture / 'positions.f32']
    np.testing.assert_array_equal(np.fromfile(files[0], '<f4').reshape(8, 3), baseline['position_ids'])
    inputs, ops, outputs, expected = ['8x3xf32'], [], [], []
    for i, name in enumerate(('q', 'k')):
        files.extend([fixture / (name + '.bf16'), fixture / (name + '_gamma.f32')])
        inputs.extend(['8x128xbf16', '128xf32'])
        if baseline['checks'][name]['hardware']['outside_tolerance']:
            raise ValueError('The Q/K reference did not pass its hardware check')
        expected.append(np.fromfile(fixture / f'actual.{i}.bin', '<u2').reshape(8, 128))
        n = i * 3
        ops.extend([
            f'%{n} = ftlpu.kernel.rms_norm %arg{2*i+1}, %arg{2*i+2} '
            f'{{axis = -1 : i64, epsilon = 1.0e-5 : f32, ftlpu.logical_name = "{name}_norm", '
            f'ftlpu.logical_region = {n} : i64}} : (tensor<8x128xbf16>, tensor<128xf32>) -> tensor<8x128xf32>',
            f'%{n+1} = ftlpu.kernel.reshape %{n} {{ftlpu.logical_name = "{name}_heads", '
            f'ftlpu.logical_region = {n+1} : i64}} : (tensor<8x128xf32>) -> tensor<8x1x128xf32>',
            f'%{n+2} = ftlpu.kernel.multi_axis_rope %{n+1}, %arg0 '
            f'{{frequencies_per_axis = 16 : i64, ftlpu.logical_name = "{name}_mm_rope", '
            f'ftlpu.logical_region = {n+2} : i64, theta = 1.0e4 : f32}} : '
            '(tensor<8x1x128xf32>, tensor<8x3xf32>) -> tensor<8x1x128xbf16>'
        ])
        outputs.append(f'%{n+2}')
    return files, inputs, ops, outputs, '8x1x128xbf16', expected


def check_visual_baseline(out, files, report):
    # Retain the released visual test limits AND report every difference
    # from the older FP16 LUT approximation. The native gate is bit exact.
    x = (np.fromfile(files[0], '<u2').astype('<u4') << 16).view('<f4').reshape(320, 2048)
    gain = np.fromfile(files[1], '<f4').reshape(2048)
    old = bf16_bits(normalized(x, gain, 1.e-5, 320))
    actual = np.fromfile(out / 'actual.0.bin', '<u2').reshape(old.shape)
    a, b = ((v.astype('<u4') << 16).view('<f4').astype('f8') for v in (actual, old))
    error = np.abs(a-b)
    legacy = report['legacy_fp16_lookup'] = dict(
        changed=int(np.count_nonzero(actual != old)), max_abs=float(error.max()),
        tail_changed=int(np.count_nonzero(actual[:, 1920:] != old[:, 1920:])),
        relative_l2=float(np.linalg.norm(a-b) / np.linalg.norm(b)),
        outside_tolerance=int(np.count_nonzero(error > 2.e-5 + .008 * np.abs(b))),
        atol=2.e-5, rtol=.008, relative_l2_limit=.001)
    assert legacy['relative_l2'] <= legacy['relative_l2_limit'] and legacy['outside_tolerance'] == 0


def check(out, target, expected, report):
    meta = json.loads(target.read_bytes())
    assert meta['sxm']['transpose_architecture'] == 'fifo'
    topo = meta['topology']
    lanes = topo['tiles_per_slice'] * topo['lanes_per_tile']
    assert lanes == 320
    log = (out / 'compiled_stage_file_runner.log').read_text()
    assert 'sxm_architecture=fifo' in log.split()
    timing = report['runtime'] = runtime_metrics(out)
    assert not timing['host_operations'] and timing['execution_epochs'] == 1
    image, icu = out / 'actual.runtime.ftlpu', out / 'runtime_icu_programs'
    report['runtime_sha256'] = sha(image)
    assert check_native_exports(image, icu, {'NVX1'}) > 0
    with (icu / 'vxm_program.csv').open(newline='', encoding='utf-8-sig') as stream:
        repeats = [int(r['repeat']) for r in csv.DictReader(stream)
                   if [int(r[f'Q{i}']) for i in range(4)] == [32, 3, 0, 25]]
    assert repeats == [min(lanes, a.shape[1]-c) for a in expected for c in range(0, a.shape[1], lanes)], repeats
    report['square_sum_repeats'] = repeats
    usage = report['utilization'] = measure_model_compute(
        out, timing['output_ready_cycle'], meta['throughput']['mxms_per_hemisphere'],
        lanes * lanes, {'normalization_and_rotary': 0}, vxm_slots=meta['vxm']['alus'])
    assert usage['compute_window']['vxm_slot_cycles'] and not usage['compute_window']['mxm_slot_cycles']
    for i, ref in enumerate(expected):
        actual = np.fromfile(out / f'actual.{i}.bin', '<u2').reshape(ref.shape)
        report['checks'].append(dict(shape=list(ref.shape), changed=int(np.count_nonzero(actual != ref)),
                                     reference_sha256=hashlib.sha256(ref.tobytes()).hexdigest()))
        np.testing.assert_array_equal(actual, ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--target-config', type=Path, default=ROOT.parent / 'FTLPU-CMODEL/config/ftlpu-max.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--visual', action='store_true', help='Test visual norm1 instead of Q/K')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Checks require a Python interpreter without -O')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    fixture = args.fixture or H3 / ('video_vae/block0_7x16x16/segmented/qkv_rows_0_320'
                                    if args.visual else 'joint_head0_s8')
    report = dict(status='failed', command=sys.argv, checks=[], persistent_state=[],
                  target_sha256=sha(args.target_config))
    try:
        files, inputs, ops, outputs, dtype, expected = describe(fixture, args.visual)
        report['inputs'] = {p.name: sha(p) for p in files}
        types = ', '.join([f'tensor<{dtype}>'] * len(outputs))
        args_ir = ', '.join(f'%arg{i}: tensor<{t}>' for i, t in enumerate(inputs))
        paths = json.dumps([p.resolve().as_posix() for p in files])
        source = [f'module {{ func.func @decoder_layer({args_ir}) -> ({types}) attributes {{'
                  f'ftlpu.artifact_directory = "{out.as_posix()}", ftlpu.logical_inputs = {paths}}} {{',
                  *ops, 'return ' + ', '.join(outputs) + ' : ' + types, '}', '}']
        (out / 'kernel.mlir').write_text('\n'.join(source), encoding='utf8')
        execute_resident_kernel(args, out, report)
        if args.visual:
            check_visual_baseline(out, files, report)
        check(out, args.target_config, expected, report)
        report['status'] = 'passed'
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report['checks'])


if __name__ == '__main__':
    main()
