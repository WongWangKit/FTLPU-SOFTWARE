"""Qwen3.5 GDN causal Conv1D with sequence positions in LPU32 vector lanes."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from activation_batch_matmul_test import LogicalGraph, compile_graph, run


def bf16_values(path, shape):
    return (np.fromfile(path, '<u2').astype('<u4') << 16).view('<f4').reshape(shape)


def execution_stats(folder):
    with (folder/'runtime.pipeline.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    last = next(line for line in reversed((folder/'execution.log').read_text().splitlines())
                if line.startswith('cycles='))
    stats = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', last)}
    uploads = [r for r in rows if r['resource']=='C2C.HostInput']
    downloads = [r for r in rows if r['resource']=='C2C.HostOutput']
    stats.update(input_upload_cycles=sum(int(r['end'])-int(r['start']) for r in uploads),
                 output_readback_cycles=sum(int(r['end'])-int(r['start']) for r in downloads),
                 end_to_end_cycles=max(int(r['end']) for r in downloads))
    def issue_count(events):
        return sum(int(re.search(r'issues=(\d+)', r['detail'])[1]) for r in events)
    stats['wide_transpose_issues'] = issue_count(r for r in rows if r['resource'].endswith('.Transpose')
                                                and 'architecture=wide' in r['detail'])
    stats['fifo_transpose_issues'] = issue_count(r for r in rows if 'architecture=fifo' in r['detail'])
    stats['vector_permute_issues'] = issue_count(r for r in rows if 'mode=vector' in r['detail'])
    stats['bank_vector_issues'] = issue_count(r for r in rows if 'src=transpose_bank' in r['detail'])
    stats['block_permute_issues'] = issue_count(r for r in rows if r['resource'].endswith('.Permute')
                                               and 'mode=vector' not in r['detail'])
    stats['local_transpose_issues'] = issue_count(r for r in rows if r['resource'].endswith('.Transpose')
                                                 and 'architecture=' not in r['detail'])
    return stats


def main():
    root = Path(__file__).resolve().parents[2]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--package', type=Path, default=root/'results/qwen3_5_0_8b_decoder_layer_prefill/package')
    cli.add_argument('--build-dir', type=Path, default=root/'build-ftlpu-vs2026-direct')
    cli.add_argument('--output-dir', type=Path, default=root/'results/qwen3_5_fifo_sxm/conv_native_seq32')
    cli.add_argument('--channels-per-branch', type=int, default=32,
                     help='number of distinct channels sampled per Q, K and V branch')
    cli.add_argument('--sxm-architecture', choices=('fifo','wide'), default='fifo')
    cli.add_argument('--implementation', choices=('native',), default='native',
                     help='native GDN convolution with token-major inputs and outputs')
    args = cli.parse_args()
    out, pkg = args.output_dir.resolve(), args.package.resolve()
    metadata = json.loads((pkg/'metadata.json').read_text())
    proof = metadata['checkpoint_provenance']
    weight_hash = proof['tensors'][metadata['source_tensors']['conv1d']]['sha256']
    if hashlib.sha256((pkg/'conv1d.bf16.bin').read_bytes()).hexdigest() != weight_hash:
        raise ValueError('conv1d binding differs from the published checkpoint tensor')
    length, width = metadata['seq_len'], metadata['conv_width']
    key = metadata['linear_key_head_dim'] * metadata['linear_num_key_heads']
    if length != 32 or metadata['linear_conv_kernel_dim'] != 4:
        raise ValueError('this LPU32 test requires 32 prompt tokens and 4 taps')
    blocks = [(0, key), (key, 2*key), (2*key, width)]
    n = args.channels_per_branch
    if not 1 <= n <= min(b-a for a,b in blocks):
        raise ValueError('invalid number of channels per branch')
    channels = np.concatenate([np.linspace(a, b-1, n, dtype=int) for a,b in blocks])
    x = bf16_values(pkg/'golden.qkv_projected.bf16.bin', (length, width))[:,channels].T.copy()
    weight = bf16_values(pkg/'conv1d.bf16.bin', (width, 4))[channels]
    golden = bf16_values(pkg/'golden.conv_qkv.bf16.bin', (length,width))[:,channels].T
    graph = LogicalGraph()
    outputs = [graph.conv(part.T.copy(), kernel)
               for part, kernel in zip(np.split(x, 3), np.split(weight, 3))]
    target = root.parent/'FTLPU-CMODEL/config/ftlpu-lpu32.json'
    exe, env, program = compile_graph(graph, outputs, out, args.build_dir.resolve(), target,
                                      fp32_spills=True, sxm_architecture=args.sxm_architecture)
    run([exe('runtime', 'compiled_stage_file_runner'), program, out/'inputs.txt', out/'actual',
         out/'runtime.pipeline.csv'], out/'execution.log', env)
    run([exe('runtime', 'ftlpu_icu_program_export'), out/'actual.runtime.ftlpu', out/'runtime_icu_programs',
         '--pre-execution-dir', out/'actual.pre_execution', '--compute-imem-segments'], out/'export.log', env)
    actual = np.concatenate([bf16_values(out/f'actual.{i}.bin', (length,n)).T for i in range(3)])
    taps = np.pad(x, ((0,0),(3,0)))
    z = sum(taps[:,i:i+length] * weight[:,i,None] for i in range(4))
    expected = z / (1 + np.exp(-z))
    def nrmse(ref):
        return float(np.linalg.norm(actual - ref) / np.linalg.norm(ref))
    stats = execution_stats(out)
    issues = stats['vector_permute_issues']
    cosine = float(np.vdot(actual, golden) / (np.linalg.norm(actual)*np.linalg.norm(golden)))
    result = dict(model=metadata['model'], revision=proof['revision'], conv_weight_sha256=weight_hash,
                  implementation=args.implementation, sxm_architecture=args.sxm_architecture,
                  input_output_layout='token_major',
                  scope='GDN four-tap causal Conv1D + SiLU, zero initial state',
                  sequence_length=length, channels_per_branch=n, channels_tested=len(channels),
                  operator_values=actual.size, runtime_vector_issues=issues,
                  nrmse_same_inputs=nrmse(expected), nrmse_saved_model_reference=nrmse(golden),
                  cosine_saved_model_reference=cosine,
                  runtime=stats)
    # Check each branch and the first three positions independently so that
    # a wrap-around leak cannot hide in the aggregate error.
    errors = [float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)) for a,b in
              [(part,ref) for part,ref in zip(np.split(actual,3),np.split(expected,3))]
              + [(actual[:,i],expected[:,i]) for i in range(3)]]
    retired_issues = sum(stats[name] for name in ('wide_transpose_issues', 'vector_permute_issues',
                                                      'block_permute_issues', 'local_transpose_issues'))
    passed = (retired_issues == 0 and cosine >= .999 and
              max(errors + [result['nrmse_same_inputs'], result['nrmse_saved_model_reference']]) < .02)
    result.update(status='passed' if passed else 'failed', branch_and_boundary_nrmse=errors)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    if not passed:
        raise AssertionError(result)


if __name__ == '__main__':
    main()
