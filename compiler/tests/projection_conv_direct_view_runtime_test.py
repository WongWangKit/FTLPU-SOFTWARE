"""Native projection addresses feed bilateral Conv1D and word-view L2Norm."""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from qwen3_5_logical_graph import LogicalGraph
from import_hf_decoder_layer import bf16
from lpu32_trace_utilization import measure_trace


def record_utilization(out, target_config, macs):
    target = json.loads(target_config.read_text())
    throughput = target['throughput']
    usage = measure_trace(out, None, mxms_per_hemisphere=throughput['mxms_per_hemisphere'])
    word = (target['topology']['tiles_per_slice'] * target['topology']['lanes_per_tile']
            * target['mem']['bytes_per_lane'])
    capacity = (sum(unit.startswith('MXM.') for unit in usage['active'])
                * throughput.get('mxm_rows', word) * throughput.get('mxm_columns', word))
    for key in ('input_to_output_ready', 'compute_window'):
        window = usage[key]
        window['mxm_useful_mac_utilization'] = macs / (window['cycles'] * capacity)
    usage['logical_projection_macs'] = macs
    (out / 'utilization.json').write_text(json.dumps(usage, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('compile', 'graph-compile', 'runner', 'target-config', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--channels', type=int, default=2048)
    parser.add_argument('--seq-len', type=int, choices=(32,64), default=32)
    parser.add_argument('--wide-sxm', action='store_true')
    parser.add_argument('--repeated-public-word', action='store_true',
                        help='Export the same Conv1D word twice to exercise a public gather')
    parser.add_argument('--shared-reduction-input', action='store_true',
                        help='Also consume the first L2 head with an RMSNorm')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(dict(status='pending')))
    rng = np.random.default_rng(821)
    x = bf16(rng.normal(0, .4, (args.seq_len, args.channels)))
    w = bf16(rng.normal(0, .3, (args.channels, 4)))
    graph = LogicalGraph()
    pw = rng.integers(-16, 17, (args.channels, 64), dtype=np.int8)
    raw = bf16(rng.normal(0, .2, (args.seq_len, 64)))
    projected = graph.project('projection', raw, pw, .01)
    result = graph.conv(projected, w)
    names=['l2'] if args.seq_len==32 else ['l2.chunk0','l2.chunk1']
    normalized = [graph.norm(name, result[first:first+32].reshape(-1,128),
                            np.ones(128),1e-6,False)
                  for name,first in zip(names,range(0,args.seq_len,32))]
    x = bf16(raw @ bf16(pw.astype(np.float32) * .01).T)
    outputs = [result, *normalized]
    if args.shared_reduction_input:
        outputs.append(graph.norm('fanout_rms', result[:, :128], np.ones(128), 1e-6))
    if args.repeated_public_word:
        repeated_index = len(outputs)
        outputs.append(result[:1, :32].repeat(2, axis=0))
    logical = graph.write(out / 'graph', outputs)
    kernel, binary = out / 'kernel.mlir', out / 'program.ftlpu'
    commands = [
        [str(args.graph_compile.resolve()), '--input', str(logical), '--output', str(kernel), '--emit-kernel'],
        [str(args.compile.resolve()), '--input', str(kernel), '--input-stage', 'kernel', '--output', str(binary), '--icu-compression', 'raw-macro', '--mxm-execution', 'ws'],
    ]
    if args.wide_sxm:
        os.environ['FTLPU_FILE_RUNNER_SXM_ARCHITECTURE']='wide'
        os.environ['FTLPU_FILE_RUNNER_MODEL_SESSION']='1'
    for index, command in enumerate(commands):
        with (out / f'compile{index}.log').open('w') as log:
            subprocess.run(command + ['--target-config', str(args.target_config.resolve())], stdout=log, stderr=subprocess.STDOUT, check=True)
        if index == 0 and args.wide_sxm:
            kernel.write_text(kernel.read_text().replace('module {','module attributes {ftlpu.sxm_wide = true, ftlpu.l2_head_partition = true} {',1))
    with (out / 'execution.log').open('w') as log:
        subprocess.run([str(args.runner.resolve()), str(binary), str(out / 'inputs.txt'),
                        str(out / 'actual'), str(out / 'runtime.pipeline.csv')], stdout=log, stderr=subprocess.STDOUT, check=True)
    if args.wide_sxm:
        exporter = args.runner.with_name('ftlpu_icu_program_export' + args.runner.suffix)
        subprocess.run([str(exporter.resolve()), str(out / 'actual.runtime.ftlpu'),
                        str(out / 'runtime_icu_programs'), '--pre-execution-dir',
                        str(out / 'actual.pre_execution'), '--compute-imem-segments'], check=True)
    expected = np.zeros_like(x)
    for token in range(len(x)):
        for tap in range(4):
            source = token + tap - 3
            if source >= 0:
                expected[token] += x[source] * w[:, tap]
    expected = bf16(expected)
    expected = bf16(expected / (1 + np.exp(-expected)))
    actual = (np.fromfile(out / 'actual.0.bin', '<u2').astype(np.uint32) << 16).view(np.float32).reshape(x.shape)
    error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    norm_actual = np.concatenate([(np.fromfile(out/f'actual.{i+1}.bin','<u2').astype(np.uint32)<<16)
                                 .view(np.float32).reshape(-1,128) for i in range(len(normalized))])
    norm_ref = expected.reshape(-1,128)
    norm_ref = norm_ref / np.sqrt(np.sum(norm_ref*norm_ref,axis=1,keepdims=True)+1e-6)
    norm_error = float(np.linalg.norm(norm_actual-norm_ref)/np.linalg.norm(norm_ref))
    assert norm_error < .02, norm_error
    plan = json.loads((out / 'graph_plan.json').read_text())
    native_handoff = any(item.get('decision') == 'partition_complete_reduction_rows'
                         for item in plan['strategy_selections'])
    if native_handoff:
        assert not any(edge['phase'] == name or edge['phase'].startswith(name + '.')
                       for edge in plan['linker_mem_transports'] for name in names)
    fanout_error = None
    if args.shared_reduction_input:
        produced = np.fromfile(out / f'actual.{len(normalized)+1}.bin', '<u2')
        actual_rms = (produced.astype(np.uint32) << 16).view(np.float32).reshape(-1, 128)
        first_head = expected[:, :128]
        reference = first_head / np.sqrt(np.mean(first_head**2, axis=1, keepdims=True) + 1e-6)
        fanout_error = float(np.linalg.norm(actual_rms - reference) / np.linalg.norm(reference))
        assert fanout_error < .02, fanout_error
        # All L2 nodes cover these overlapping columns. The independent RMS
        # reader requires preserving their ownership at the Conv output.
        assert not native_handoff
        assert any(edge.get('consumer') == 'fanout_rms'
                   and edge.get('requirement') == 'retain_native_word_order'
                   for selection in plan['strategy_selections'] for edge in selection.get('edges', []))
    if args.repeated_public_word:
        repeated = np.fromfile(out / f'actual.{repeated_index}.bin', '<u2').reshape(2, 32)
        original = np.fromfile(out / 'actual.0.bin', '<u2')[:32]
        assert np.array_equal(repeated, np.tile(original, (2, 1)))
        assert any(item["name"] == f"graph.-3:{repeated_index}"
                   for item in plan["memory_resource_allocations"])
    schedule=(out/'decoder_layer.schedule.mlir').read_text()
    phases = re.findall(r'name = "([^"]+)"', schedule)
    for name, value in zip(names, normalized):
        suffix = '.l2norm.sxm_vxm_streaming' if args.wide_sxm else '.l2norm.transpose_native_group'
        pattern = re.compile(re.escape(name) + r'(?:\.rows(\d+))?' + re.escape(suffix))
        tiles = [match.group(1) for phase in phases if (match := pattern.fullmatch(phase))]
        assert tiles, (name, suffix)
        if args.wide_sxm:
            assert sorted(int(row or 0) for row in tiles) == list(range(0, value.shape[0], 32))
    if args.wide_sxm:
        assert 'l2norm.prepare_sxm_pair' not in schedule
        assert 'l2norm.replicate_feedback_tile' not in schedule
    assert 'l2.l2norm.transpose_input' not in schedule
    primary = schedule.split('name = "conv1d_silu.block0.operand"',1)[1].split('name = "conv1d_silu.block0.depthwise_conv1d"',1)[0]
    assert not re.search(r'opcode = "write"[^\n]*slice = 3[45] :', primary), 'Conv ingress copy returned'
    print('L2 NRMSE',norm_error)
    assert np.isfinite(actual).all() and error < .01, error
    report = dict(status='passed', shape=list(x.shape), l2_nrmse=norm_error,
                  nrmse=error, max_abs_error=float(np.max(np.abs(actual-expected))),
                  native_handoff=native_handoff)
    if fanout_error is not None:
        report['fanout_rms_nrmse'] = fanout_error
    if args.wide_sxm:
        record_utilization(out, args.target_config, args.seq_len * raw.shape[1] * args.channels)
        report['utilization'] = 'utilization.json'
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
