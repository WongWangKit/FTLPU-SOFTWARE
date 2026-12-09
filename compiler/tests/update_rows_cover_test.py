"""Verify that folding full row covers preserves update order and other users."""
import argparse
import json
from pathlib import Path

import numpy as np

from deepseek_v41_indexer_test import execute
from deepseek_v41_swa_test import Model


def run_case(args, name, offsets, expose_first):
    folder = args.output_dir.resolve() / name
    folder.mkdir(parents=True, exist_ok=True)
    model = Model(folder, False)
    base = np.arange(8 * 32, dtype='f4').reshape(8, 32) % 59
    model.input('base', base)
    tensor = 'base'
    expected = base.copy()
    outputs = {}
    for index, (start, count) in enumerate(offsets):
        data = base[:count] + (index + 1) * 64
        update = model.input(f'rows{index}', data)
        tensor = model.op(f'updated{index}', 'update_rows', [tensor, update], base.shape,
                          f'offset={start}:i64', generic=True)
        expected[start:start + count] = data
        if index == 0 and expose_first:
            outputs[tensor] = expected.copy()
    # Exercise the row view through a real device consumer.
    result = model.op('result', 'vector_alu', [tensor, tensor], base.shape,
                      'kind="multiply",use_immediate=true,immediate=1.0:f32,reduce=false')
    outputs[result] = expected
    record, actual = execute(args, model, list(outputs), outputs,
                             dict.fromkeys(outputs, 'bf16'), name, export_columns=False)
    for key, reference in outputs.items():
        np.testing.assert_array_equal(actual[key], reference)
    plan = json.loads((folder / 'graph_plan.json').read_text())
    uses_base = any(src['logical_argument'] == 0 for src in plan['input_sources'])
    needs_base = expose_first or any(all(not (start <= row < start + count)
                                          for start, count in offsets) for row in range(8))
    assert uses_base == needs_base, name
    record.update(status='passed', base_loaded=uses_base)
    (folder / 'summary.json').write_text(json.dumps(record, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('build-dir', 'output-dir', 'target-config'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    for name, offsets, expose_first in (
            ('forward', [(0, 3), (3, 5)], False),
            ('reverse', [(3, 5), (0, 3)], False),
            ('gap', [(0, 3), (4, 4)], False),
            ('overlap', [(0, 4), (2, 5)], False),
            ('retained_first', [(0, 3), (3, 5)], True)):
        run_case(args, name, offsets, expose_first)
