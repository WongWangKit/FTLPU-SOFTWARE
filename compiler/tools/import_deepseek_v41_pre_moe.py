"""Import layer norms, FFN mHC coefficients and both attention output projections."""
import argparse
from pathlib import Path

from import_deepseek_v41_indexer import import_tensors

SPECS = {
    'attn_norm': ('attn_norm.weight', 'BF16', [5120]),
    'ffn_norm': ('ffn_norm.weight', 'BF16', [5120]),
    'fn': ('hc_ffn_fn', 'F32', [24, 20480]),
    'scale': ('hc_ffn_scale', 'F32', [3]),
    'base': ('hc_ffn_base', 'F32', [24]),
    'wo_a_scale': ('attn.wo_a.scale', 'F8_E8M0', [256, 128]),
    'wo_b_scale': ('attn.wo_b.scale', 'F8_E8M0', [160, 256]),
    'wo_a': ('attn.wo_a.weight', 'F8_E4M3', [8192, 4096]),
    'wo_b': ('attn.wo_b.weight', 'F8_E4M3', [5120, 8192]),
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('output', 'cached-index', 'cached-header'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    import_tensors(args.output, args.cached_index, args.cached_header, SPECS, namespace='')
