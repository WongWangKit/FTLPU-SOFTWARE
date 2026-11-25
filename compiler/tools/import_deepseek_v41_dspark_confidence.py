"""Extract the final DSpark confidence projection at its original BF16 precision."""
import argparse
import json
from pathlib import Path
from import_deepseek_v41_indexer import import_tensors
from import_deepseek_v41_layer0_qkv import INDEX_SHA,sha,pinned_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('output','cached-index'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    index=a.cached_index.read_bytes()
    assert sha(index)==INDEX_SHA
    names=[n for n in json.loads(index)['weight_map'] if n.startswith('mtp.') and n.endswith('.confidence_head.proj.weight')]
    if len(names)!=1:raise ValueError('Expected one final DSpark confidence head')
    cfg=json.loads(pinned_config())['text_config']
    shape=[1,cfg['hidden_size']+cfg['dspark_markov_rank']]
    import_tensors(a.output,a.cached_index,None,{'weight':('confidence_head.proj.weight','BF16',shape)},int(names[0].split('.')[1]),'','mtp')


if __name__=='__main__':main()
