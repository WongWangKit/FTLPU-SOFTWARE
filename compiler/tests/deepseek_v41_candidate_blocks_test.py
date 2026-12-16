"""Check L20's causal block shortlist from run-time scores at the first real eviction."""
import argparse
import json
from pathlib import Path
import numpy as np

from deepseek_v41_indexer_test import execute
from deepseek_v41_swa_test import Model
from import_deepseek_v41_layer0_qkv import pinned_config


def reference(scores, width, keep, position):
    t, c = scores.shape
    blocks = (c + width - 1) // width
    result = np.zeros((t, blocks), 'f4')
    for row in range(t):
        live = min(position + row + 1, c)
        visible = (live + width - 1) // width
        padded = np.full(visible * width, -np.inf, 'f4')
        padded[:live] = scores[row, :live]
        maxima = padded.reshape(visible, width).max(axis=1)
        maxima[-1] = np.inf
        selected = np.argsort(-maxima, kind='stable')[:keep]
        result[row, selected] = 1
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('build-dir', 'target-config', 'output-dir'):
        p.add_argument('--' + arg, type=Path, required=True)
    p.add_argument('--tokens', type=int, default=1)
    p.add_argument('--positions', type=int, default=16385)
    p.add_argument('--seed', type=int, default=411201)
    p.add_argument('--resident-vxm', action='store_true',
                   help='Use FP32 resident VXM output boundaries and require a native image')
    a = p.parse_args()
    cfg = json.loads(pinned_config())['text_config']
    width, keep = cfg['candidate_block_size'], cfg['candidate_topk_blocks']
    assert 1 <= a.tokens <= 32 and a.tokens <= a.positions <= (keep+1)*width
    scores = np.random.default_rng(a.seed).normal(size=(a.tokens, a.positions)).astype('f4')
    position = a.positions-a.tokens
    # An unusually weak last block must still be pinned at the eviction boundary.
    if a.positions > keep*width:
        scores[:,keep*width:] = -100
    gold = reference(scores, width, keep, position)
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = Model(out,False)
    model.input('scores', scores, 'f32')
    model.op('mask','candidate_block_mask',['scores'],gold.shape,
             f'block_size={width}:i64,keep_blocks={keep}:i64,query_position={position}:i64',dtype='f32',generic=True)
    rec, actual = execute(a,model,['mask'],{'mask':gold},{'mask':'f32'},
        'L20 candidate source from synthetic runtime logits; compressed block-mask output only',
        dict(layer=cfg['candidate_source_layer_id'],tokens=a.tokens,position=position,positions=a.positions,
             block_size=width,keep_blocks=keep,seed=a.seed),export_columns=False)
    try:
        np.testing.assert_array_equal(actual['mask'],gold)
        rec.update(status='passed',evicted_blocks=np.flatnonzero(gold[-1]==0).tolist(),
                   newest_pinned=bool(gold[-1,-1]))
    except Exception as err:
        rec.update(status='failed',error=str(err))
        raise
    finally:
        (out/'summary.json').write_text(json.dumps(rec,indent=2)+'\n')


if __name__=='__main__':
    main()
