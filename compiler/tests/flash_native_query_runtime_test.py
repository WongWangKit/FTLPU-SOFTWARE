"""Projection -> Flash query reads and native context export through raw Macro."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

from activation_batch_matmul_test import LogicalGraph, bf16
from attention_graph import flash_attention
from dense_attention_core_test import reference
from glm4_attention_comparison_test import execute
from glm4_decode_test import errors
from glm4_flash_packed_u_test import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir', 'target-config', 'output-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--dims', nargs='+', type=int, default=[128, 512])
    args = parser.parse_args()
    args.build_dir, args.target_config, args.output_dir = (
        p.resolve() for p in (args.build_dir, args.target_config, args.output_dir))
    extension = '.exe' if sys.platform == 'win32' else ''
    provenance = dict(
        compiler_sha256=sha(args.build_dir/'compiler'/('ftlpu-compile'+extension)),
        runner_sha256=sha(args.build_dir/'runtime'/('compiled_stage_file_runner'+extension)),
        clock_mhz=json.loads(args.target_config.read_text())['external_memory']['lpu_clock_mhz'])
    results = []
    for dim in args.dims:
        rng = np.random.default_rng(712+dim)
        heads, kvheads = 4, 2
        x = bf16(rng.normal(0, .1, (32, 64)).astype('f4'))
        weight = rng.integers(-5, 6, (heads*dim, 64), dtype=np.int8)
        key = bf16(rng.normal(0, .3, (1, 32, kvheads, dim)).astype('f4'))
        value = bf16(rng.normal(0, .4, key.shape).astype('f4')
                     + np.arange(32, dtype='f4')[None, :, None, None]/8)
        graph = LogicalGraph()
        projected = graph.project('query_projection', x, weight, .125)
        context = flash_attention(graph, 'attention', projected.reshape(1, 32, heads, dim),
                                  key, value, causal=True)
        folder = args.output_dir/f'dim{dim}'
        (actual_q, actual), phase = execute(args, 1, 'flash',
            (graph, [projected, context.reshape(32, heads*dim)]), folder, provenance)
        expected = reference(actual_q.reshape(1, 32, heads, dim), key, value, dim**-.5, True, 0)
        metrics = errors(actual.reshape(expected.shape), expected)
        assert np.isfinite(actual).all() and metrics['relative_l2'] < .01, metrics
        first = errors(actual.reshape(expected.shape)[:, 0],
                       np.repeat(value[:, 0], heads//kvheads, axis=1))
        assert first['relative_l2'] < .01, first
        plan = json.loads((folder/'graph_plan.json').read_text())
        native = [a for n in plan['nodes'] for a in n.get('access_plans', [])
                  if a.get('strategy') == 'flash_native_query_addresses']
        assert native and sum(a['vectors'] for a in native) == 32*heads*dim//32, native
        transports = plan['linker_mem_transports']
        assert not any(t['phase'] == 'validation_export.1' for t in transports), transports
        assert not any(t['phase'].startswith('attention') and t['destination_slice'] == 0
                       and t['destination_bank'] == 0 for t in transports), transports
        results.append(dict(dim=dim, status='passed', metrics=metrics, phase=phase,
                            native_query=native))
    (args.output_dir/'summary.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps([dict(dim=r['dim'], status=r['status'], metrics=r['metrics']) for r in results]))


if __name__ == '__main__':
    main()
