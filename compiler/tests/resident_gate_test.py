"""Require explicit BF16 rounding on both sides of a native gated product."""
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


def audit_gate_frames(directory, report, *, check_chains, paired_rows=None, paired_product=True,
                      check_row_chains=False):
    """Inspect the instructions actually accepted by the device session."""
    with (directory / 'vxm_program.csv').open(newline='') as stream:
        commands = list(csv.DictReader(stream))
    original = []
    for row in commands:
        # Only internal stages can read Original. The first stage of each
        # chain uses a stream or an immediate with a different encoding.
        length = 2 << ((int(row['global']) >> 12) & 3)
        for q in range(1, 8):
            if q % length == 0 or not int(row['active_mask']) & (1 << q):
                continue
            word = int(row[f'Q{q}'])
            rhs = (word >> (3 if q % 2 else 5)) & 3
            if rhs == 0 and word & 7 in (1, 2, 3, 5):
                original.append((int(row['pc']), q, word & 7))
    repeats = [int(row['repeat']) for row in commands]
    report['native_gate'] = dict(commands=len(commands), original_operands=original,
                                 row_repeats=repeats)
    if paired_rows is not None:
        # Each side must process a different half of the rows. Numerical
        # verification below catches a reader that replays one side twice.
        assert paired_rows >= 4 and paired_rows % 2 == 0
        # Each active chain handles one disjoint row interval on both
        # sides. Short products can still use one mirrored interval.
        assert len(repeats) >= 3
        splits = []
        for pc, row in enumerate(commands):
            length = 2 << ((int(row['global']) >> 12) & 3)
            mask = int(row['active_mask'])
            heads = [q for q in range(0, 8, length) if mask & (1 << q)]
            assert heads and mask == sum(((1 << length) - 1) << q for q in heads), (pc, mask)
            # The short reciprocal starts at Q2 and Q6 so that each
            # two-stage chain ends on a reciprocal LUT (Q3 and Q7).
            if heads == [2, 6]:
                assert pc == 4 and length == 2 and int(row['global']) == 609, row
                assert int(row['immediate_mask']) == ((1 << 2) | (1 << 6)), row
                assert (int(row['Q2']), int(row['Q3'])) == (32, 6), row
            else:
                assert heads == list(range(0, 8, 8 // len(heads))), (pc, heads)
            for head in heads[1:]:
                for stage in range(length):
                    for field in ('Q', 'immediate'):
                        assert row[f'{field}{head + stage}'] == row[f'{field}{heads[0] + stage}'], (
                            pc, field, head, stage)
            halves = 1 if not paired_product and pc >= len(commands) - 2 else 2
            splits.append(halves * len(heads))
            assert repeats[pc] * splits[-1] == paired_rows, (pc, repeats, splits)
        report['native_gate']['row_partitions'] = splits
        if check_row_chains:
            # Exp, reciprocal and Newton use two chains per side.
            # The short binary stages split each side into four.
            assert splits == [8, 4, 8, 8, 4, 4, 8, 8, 8, 8, 8], splits
    if check_chains:
        # One complete word of BF16 inputs, no repeat-limit split. The
        # stable sigmoid and Newton correction must retain the head LHS.
        assert any(op == 5 for _, _, op in original), 'missing max with original gate'
        assert any(q > 1 and op == 3 for _, q, op in original), 'missing Newton multiply'
        assert len(commands) <= 11, 'gate was split into extra resident frames'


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
    paired = args.check_paired_rows or args.check_paired_activation or args.check_row_chains
    if (args.check_native_chains or paired) and (width != lanes or args.rows > lanes):
        raise ValueError('Chain audit requires one full word and at most one tile of rows')
    if paired and (args.rows < 4 or args.rows % 2):
        raise ValueError('Paired row audit requires an even number of rows >= 4')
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
    audit_gate_frames(out / 'runtime_icu_programs', report,
                      check_chains=args.check_native_chains or paired,
                      paired_rows=args.rows if paired else None,
                      paired_product=not args.check_paired_activation, check_row_chains=args.check_row_chains)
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
    parser.add_argument('--check-native-chains', action='store_true',
                        help='Check the single-tile NVX1 command budget and Original operands')
    split = parser.add_mutually_exclusive_group()
    split.add_argument('--check-paired-rows', action='store_true',
                       help='Check disjoint row ranges on every NVX1 frame')
    split.add_argument('--check-paired-activation', action='store_true',
                       help='Check disjoint SiLU rows and a mirrored product on short tiles')
    split.add_argument('--check-row-chains', action='store_true',
                       help='Require four independent row chains per side for eligible full-tile gate stages')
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
