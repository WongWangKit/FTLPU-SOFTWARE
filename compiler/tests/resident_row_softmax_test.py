"""Test non-causal FP32 softmax in isolation, with H3 head input or a ragged stress case."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from native_icu_export_check import check_native_exports
from resident_vector_replay import execute_resident_kernel, sha
from wan_q_projection_runtime_test import runtime_metrics

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'compiler/tools')]
from native_attention_reference import native_softmax
from lpu32_trace_utilization import measure_model_compute


def scores_for_test(fixture, keys, report):
    if keys is None:
        paths = [fixture / f'actual.{i}.bin' for i in range(2)]
        report['fixture'] = {str(p): sha(p) for p in paths}
        q, k = [(np.fromfile(p, '<u2').astype('<u4') << 16).view('<f4').reshape(8, 128)
                for p in paths]
        return q @ k.T
    if keys < 2:
        raise ValueError('need multiple keys for the stress case')
    x = np.random.default_rng(20261218).normal(0, 11, (8, keys)).astype('<f4')
    x[0] = 0
    x[1] = np.linspace(-300, 0, keys)
    x[2, -1] = 120
    x[3, 0] = x[3, -1] = 90
    return x


def check_frames(out, lanes, keys):
    """Check the actual native repeats, including a partial final reduction."""
    with (out / 'runtime_icu_programs/vxm_program.csv').open(newline='', encoding='utf-8-sig') as stream:
        frames = list(csv.DictReader(stream))
    expected = [min(lanes, keys - start) for start in range(0, keys, lanes)]
    def repeats(q0, q1):
        return [int(row['repeat']) for row in frames if (int(row['Q0']), int(row['Q1'])) == (q0, q1)]
    # Seed-first max, multiply by 0.5 + Exp, square Original, sum feedback.
    for codes in ((32, 29), (35, 6), (32, 3), (32, 25)):
        assert repeats(*codes) == expected, (codes, repeats(*codes), expected)
    for row in frames:
        if int(row['Q1']) == 6:
            assert int(row['immediate0']) == 0x3f000000
    return expected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--build-dir', type=Path, required=True)
    cli.add_argument('--target-config', type=Path, default=ROOT.parent / 'FTLPU-CMODEL/config/ftlpu-max.json')
    cli.add_argument('--output-dir', type=Path, required=True)
    cli.add_argument('--fixture', type=Path, default=ROOT / 'results/minimax_h3_fl2va_lpu_max/joint_head0_s8')
    cli.add_argument('--synthetic-keys', type=int)
    args = cli.parse_args()
    if not __debug__:
        cli.error('Checks require a Python interpreter without -O')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='failed', command=sys.argv, target_sha256=sha(args.target_config),
                  rtol=.008, atol=2e-5, relative_l2_limit=.001, persistent_state=[])
    try:
        meta = json.loads(args.target_config.read_bytes())
        assert meta['sxm']['transpose_architecture'] == 'fifo'
        scores = scores_for_test(args.fixture, args.synthetic_keys, report)
        scale = np.float32(128 ** -.5)
        src = out / 'scores.f32'
        scores.tofile(src)
        report.update(shape=list(scores.shape), input_sha256=sha(src), scale=float(scale))
        ty = f'tensor<{scores.shape[0]}x{scores.shape[1]}xf32>'
        ir = (f'module attributes {{ftlpu.vxm_output_each=true, ftlpu.vxm_rne_boundaries=true, '
              f'ftlpu.vector_bf16_rne_spill=false, ftlpu.native_output_pieces=true, '
              f'ftlpu.common_barrier_protocol=true}} {{\n'
              f'  func.func @decoder_layer(%x: {ty}) -> {ty} attributes {{'
              f'ftlpu.artifact_directory = "{out.as_posix()}", ftlpu.logical_inputs = ["{src.as_posix()}"]}} {{\n'
              f'    %p = "ftlpu.kernel.softmax"(%x) {{axis=-1:i64, scale={scale:.9e}:f32, causal=false, '
              f'ftlpu.logical_name="prob", ftlpu.logical_region=0:i64}} : ({ty}) -> {ty}\n'
              f'    return %p : {ty}\n  }}\n}}\n')
        (out / 'kernel.mlir').write_text(ir, encoding='utf8')
        execute_resident_kernel(args, out, report)
        timing = report['runtime'] = runtime_metrics(out)
        assert timing['host_operations'] == 0 and timing['execution_epochs'] == 1
        image = out / 'actual.runtime.ftlpu'
        report['runtime_sha256'] = sha(image)
        assert check_native_exports(image, out / 'runtime_icu_programs', {'NVX1'}) > 0
        topo = meta['topology']
        lanes = topo['tiles_per_slice'] * topo['lanes_per_tile']
        usage = report['utilization'] = measure_model_compute(
            out, timing['output_ready_cycle'], meta['throughput']['mxms_per_hemisphere'],
            lanes * lanes, {'softmax': 0}, vxm_slots=meta['vxm']['alus'])
        assert usage['compute_window']['vxm_slot_cycles'] and not usage['compute_window']['mxm_slot_cycles']
        report['key_repeats'] = check_frames(out, lanes, scores.shape[1])
        scaled = scores.astype('f8') * scale
        exp = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        ref = exp / exp.sum(axis=1, keepdims=True)
        actual = np.fromfile(out / 'actual.0.bin', '<f4').reshape(ref.shape)
        native = native_softmax(scores * scale, lanes)
        report['native_fp32_changed'] = int(np.count_nonzero(actual.view('<u4') != native.view('<u4')))
        report['native_fp32_max_abs'] = float(np.max(np.abs(actual - native)))
        err = np.abs(actual - ref)
        report.update(max_row_sum_error=float(np.max(np.abs(actual.astype('f8').sum(axis=1)-1))),
                      max_abs=float(err.max()), relative_l2=float(np.linalg.norm(err)/np.linalg.norm(ref)),
                      outside_tolerance=int(np.count_nonzero(err > report['atol'] + report['rtol'] * ref)))
        assert np.all(np.isfinite(actual) & (actual >= 0))
        assert report['outside_tolerance'] == 0 and report['relative_l2'] <= report['relative_l2_limit']
        np.testing.assert_array_equal(actual.view('<u4'), native.view('<u4'))
        report['status'] = 'passed'
        print(report['shape'], report['relative_l2'], timing)
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
