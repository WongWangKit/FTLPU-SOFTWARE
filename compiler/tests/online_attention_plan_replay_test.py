"""Replay short-tail online attention from saved symbolic word and transpose contracts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from activation_batch_matmul_test import compile_graph, run
from dense_attention_core_test import fixture, make_graph
from import_hf_decoder_layer import read_bf16


def bindings(directory):
    report = json.loads((directory / 'graph_plan.json').read_text())
    keys = ('memory_resource_allocations', 'weight_page_placements', 'resident_output_views',
            'linker_mem_transports', 'input_sources')
    paths = (directory / 'inputs.txt').read_text().splitlines()
    payloads = [hashlib.sha256((directory / name).read_bytes()).digest() for name in paths]
    return {key: report[key] for key in keys}, payloads


def check_saved_plan(opt, compiler, kernel, directory, target, env):
    flags = ['--target-config', target, '--mxm-execution', 'ws', '--icu-compression', 'raw-macro']
    strict = ['--require-resolved-handoffs']
    plan = directory / 'plan.mlir'
    tensor = directory / 'physical.mlir'
    schedule = directory / 'schedule.mlir'
    split = directory / 'split.ftlpu'
    run([opt, '--pipeline', 'ftlpu-kernel-to-plan', '--input', kernel, '--output', plan,
         *strict, *flags], directory / 'plan.log', env)
    bind = [opt, '--pipeline', 'ftlpu-plan-to-tensor', '--kernel-input', kernel,
            '--output', tensor, *strict, *flags]
    ir = plan.read_text()
    assert 'contract = "stream_transpose_words"' in ir and 'contract = "read_serial_identity"' in ir
    columns = next(line for line in ir.splitlines() if 'contract = "read_mxm_weight_columns"' in line)
    for old, new, diagnostic in [('offset = 0 : i64', 'offset = 1 : i64', b'relative planar word addresses'),
                                 ('row_chunk =', 'invalid_chunk =', b'missing planar word field')]:
        modified = columns.replace(old, new, 1)
        assert modified != columns
        bad = directory / 'wrong_word_view.mlir'
        bad.write_text(ir.replace(columns, modified, 1))
        rejected = subprocess.run([*bind, '--input', bad], capture_output=True, env=env)
        assert rejected.returncode and diagnostic in rejected.stderr, rejected.stderr[-2000:]
    run([*bind, '--input', plan], directory / 'bind.log', env)
    physical = bindings(directory)
    run([opt, '--pipeline', 'ftlpu-tensor-to-schedule', '--input', tensor, '--output', schedule,
         *flags], directory / 'schedule.log', env)
    run([compiler, '--input-stage', 'schedule', '--input', schedule, '--output', split, *flags],
        directory / 'assemble.log', env)
    one = directory / 'one.ftlpu'
    run([compiler, '--input-stage', 'kernel', '--input', kernel, '--output', one, *strict, *flags],
        directory / 'one.log', env)
    assert one.read_bytes() == split.read_bytes()
    assert bindings(directory) == physical
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir', 'runner', 'target-config'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    query, key, value, reference, attributes = fixture('scaled')
    graph, outputs = make_graph(query, key, value, attributes)
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        target = args.target_config.resolve()
        exe, env, _ = compile_graph(graph, outputs, directory, args.build_dir.resolve(), target,
                                    fp32_spills=True, sxm_architecture='wide')
        raw = check_saved_plan(exe('compiler', 'ftlpu_opt'), exe('compiler', 'ftlpu-compile'),
                               directory / 'kernel.mlir', directory, target, env)
        run([args.runner.resolve(), raw, directory / 'inputs.txt', directory / 'actual',
             directory / 'runtime.pipeline.csv'], directory / 'runtime.log', env)
        actual = read_bf16(directory / 'actual.0.bin', reference.shape)
        relative_l2 = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
        assert np.isfinite(actual).all() and relative_l2 < .03, relative_l2
        for index, expected in enumerate((key, value), 1):
            assert np.array_equal(read_bf16(directory / f'actual.{index}.bin', expected.shape), expected)


if __name__ == '__main__':
    main()
