"""Require explicit BF16 rounding on both sides of a native gated product."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from native_icu_export_check import check_native_exports
from resident_vector_replay import execute_resident_kernel, sha
from wan_q_projection_runtime_test import runtime_metrics

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'compiler/tools'), str(ROOT / 'tools')]
from native_vector_reference import native_silu
from lpu32_trace_utilization import measure_model_compute


def bits(x):
    raw = x.view('<u4')
    return ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16).astype('<u2')


def widen(x):
    return (x.astype('<u4') << 16).view('<f4')


def reference(gate, up):
    silu = native_silu(gate)
    product = widen(bits(silu)) * up
    expected = bits(product)
    assert np.any(expected != bits(silu * up)), 'missing SiLU rounding would be invisible'
    assert np.any(expected != (product.view('<u4') >> 16)), 'store truncation would be invisible'
    return expected


def kernel(out, rows, width, paths):
    ty = f'tensor<{rows}x{width}xbf16>'
    return f"""module {{
  func.func @decoder_layer(%gate: {ty}, %up: {ty}) -> {ty}
      attributes {{ftlpu.artifact_directory = {json.dumps(out.as_posix())}, ftlpu.logical_inputs = {json.dumps(paths)}}} {{
    %a = ftlpu.kernel.vector_alu %gate, %gate {{ftlpu.logical_name = "activation", ftlpu.logical_region = 0 : i64, kind = "silu", immediate = 0.0 : f32, use_immediate = true, reduce = false}} : ({ty}, {ty}) -> {ty}
    %p = ftlpu.kernel.vector_alu %a, %up {{ftlpu.logical_name = "gated", ftlpu.logical_region = 1 : i64, kind = "multiply", ftlpu.vector_require_fp32, immediate = 0.0 : f32, use_immediate = false, reduce = false}} : ({ty}, {ty}) -> {ty}
    return %p : {ty}
  }}
}}
"""


def check(args, out, report):
    meta = json.loads(args.target_config.read_bytes())
    top = meta['topology']
    lanes = top['tiles_per_slice'] * top['lanes_per_tile']
    assert lanes > 32 and meta['sxm']['transpose_architecture'] == 'fifo'
    width = args.columns or lanes
    shape = (args.rows, width)
    report.update(shape=shape, precision='BF16 SiLU -> FP32 multiply -> BF16', state=[])
    rng = np.random.default_rng(318)
    gate, up = (rng.integers(-120, 121, size=shape).astype('<f4') / 32 for _ in range(2))
    files = []
    for key, x in (('gate', gate), ('up', up)):
        path = out / (key + '.bf16')
        bits(x).tofile(path)
        assert np.array_equal(x, widen(bits(x)))
        files.append(path.as_posix())
    expected = reference(gate, up)
    expected.tofile(out / 'expected.bf16')
    (out / 'kernel.mlir').write_text(kernel(out, *shape, files), encoding='utf8')
    execute_resident_kernel(args, out, report)
    timing = report['runtime'] = runtime_metrics(out)
    assert not timing['host_operations']
    assert 'sxm_architecture=fifo' in (out / 'compiled_stage_file_runner.log').read_text().split()
    image = out / 'actual.runtime.ftlpu'
    report['runtime_sha256'] = sha(image)
    assert check_native_exports(image, out / 'runtime_icu_programs', {'NVX1'}) > 0
    usage = report['utilization'] = measure_model_compute(
        out, timing['output_ready_cycle'], meta['throughput']['mxms_per_hemisphere'],
        lanes * lanes, {'gate_product': 0}, vxm_slots=meta['vxm']['alus'])
    assert usage['compute_window']['vxm_slot_cycles'] and not usage['compute_window']['mxm_slot_cycles']
    actual = np.fromfile(out / 'actual.0.bin', '<u2').reshape(shape)
    report['changed'] = int(np.count_nonzero(actual != expected))
    np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--target-config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=8)
    parser.add_argument('--columns', type=int)
    args = parser.parse_args()
    if not __debug__ or args.rows < 1 or (args.columns is not None and args.columns < 1):
        parser.error('Positive dimensions and Python assertions are required')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='failed', target=sha(args.target_config), command=sys.argv)
    try:
        check(args, out, report)
        report['status'] = 'passed'
    finally:
        (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
