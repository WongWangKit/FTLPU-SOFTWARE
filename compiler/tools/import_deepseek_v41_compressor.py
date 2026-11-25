"""Import checkpoint BF16 compressor tensors for a configured global KV owner."""
import argparse
import json
from pathlib import Path

from import_deepseek_v41_indexer import import_tensors
from import_deepseek_v41_layer0_qkv import pinned_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cached-index', type=Path, required=True)
    parser.add_argument('--layer', type=int, default=2)
    args = parser.parse_args()
    config = json.loads(pinned_config())['text_config']
    if args.layer not in config['kv_source_layer_ids']:
        parser.error('Layer does not own global KV')
    width = config['head_dim']
    shape = [width, config['hidden_size']]
    specs = {'wkv': ('wkv.weight', 'BF16', shape)}
    if config['compress_ratios'][args.layer] > 1:
        specs['wgate'] = ('wgate.weight', 'BF16', shape)
    specs['norm'] = ('norm.weight', 'BF16', [width])
    import_tensors(args.output, args.cached_index, None, specs,
                   layer=args.layer, namespace='attn.compressor.')


if __name__ == '__main__':
    main()
