"""Export a Qwen3.5 GDN four-slot ring in chronological channel-major order."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from activation_batch_matmul_test import LogicalGraph, compile_graph, run


def main():
    root = Path(__file__).resolve().parents[2]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--package', type=Path, default=root/'results/qwen3_5_0_8b_decoder_layer_prefill/package')
    cli.add_argument('--build-dir', type=Path, default=root/'build-ftlpu-vs2026-direct')
    cli.add_argument('--sxm-architecture', choices=('wide','local'), default='wide')
    cli.add_argument('--output-dir', type=Path, default=root/'results/qwen3_5_vector_permute/conv_cache_export')
    args = cli.parse_args()
    pkg, folder = args.package.resolve(), args.output_dir.resolve()
    meta = json.loads((pkg/'metadata.json').read_text())
    channels, taps = meta['conv_state_shape']
    assert meta['seq_len'] == 32 and channels % 8 == 0 and taps == 4
    qkv = np.fromfile(pkg/'golden.qkv_projected.bf16.bin','<u2').reshape(32, channels)
    published = np.fromfile(pkg/'golden.conv_state.bf16.bin','<u2').reshape(channels,taps)
    if not np.array_equal(qkv[-4:].T, published):
        raise ValueError('projected QKV disagrees with the imported persistent state')
    ring = np.zeros((channels//8, taps, 8), dtype='<u2')
    cases = []
    for time, word in enumerate(qkv):
        # Prepare the input fixture in physical ring order, prior to export.
        ring[:,time % taps,:] = word.reshape(-1,8)
        length = time + 1
        if length < 29:
            continue
        out = folder/f'prefix{length}'
        head = length % taps
        storage = (ring.reshape(-1,32).astype('<u4') << 16).view('<f4')
        g = LogicalGraph()
        state = g.vector_tiles('read_state', [(storage,'bf16')],
                               lambda alu: alu.add(0,kind='cast',immediate=0,dtype='bf16'))
        # Logical view of the public [channel,tap] ABI. C++ owns layout and scheduling.
        export = state.reshape(channels//8, taps, 8)[:,(head+np.arange(taps))%taps,:]
        export = export.transpose(0,2,1).reshape(channels//8,32)
        exe, env, binary = compile_graph(g, [export], out, args.build_dir.resolve(),
                                         root.parent/'FTLPU-CMODEL/config/ftlpu-lpu32.json',
                                         sxm_architecture=args.sxm_architecture)
        run([exe('runtime','compiled_stage_file_runner'), binary,out/'inputs.txt',out/'actual',
             out/'runtime.pipeline.csv'],out/'execution.log',env)
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
             '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        actual = np.fromfile(out/'actual.0.bin','<u2').reshape(channels,taps)
        expected = published if length == 32 else qkv[length-taps:length].T
        with (out/'runtime.pipeline.csv').open(newline='') as f:
            issues = sum(int(re.search(r'issues=(\d+)',row['detail'])[1]) for row in csv.DictReader(f)
                         if 'mode=vector' in row['detail'])
        if not issues or not np.array_equal(actual,expected):
            raise AssertionError((length, issues, int(np.count_nonzero(actual!=expected))))
        cases.append(dict(tokens=length, oldest_slot=head, matched_bytes=actual.nbytes, vector_issues=issues))
    result = dict(status='passed',model=meta['model'],revision=meta['checkpoint_provenance']['revision'],
                  sxm_architecture=args.sxm_architecture,
                  scope='persistent Conv state export from supplied ring, excluding state update',
                  shape=[channels,taps],dtype='bf16',cases=cases)
    (folder/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
