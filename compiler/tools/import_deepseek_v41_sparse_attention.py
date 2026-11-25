"""Import a layer's main attention Q/KV weights from the pinned checkpoint."""
import argparse
from pathlib import Path
from import_deepseek_v41_indexer import import_tensors

SPECS={
    'wq_a':('wq_a.weight','F8_E4M3',[1280,5120]),
    'wq_a_scale':('wq_a.scale','F8_E8M0',[40,160]),
    'q_norm':('q_norm.weight','BF16',[1280]),
    'wq_b':('wq_b.weight','F8_E4M3',[32768,1280]),
    'wq_b_scale':('wq_b.scale','F8_E8M0',[1024,40]),
    'wkv':('wkv.weight','F8_E4M3',[512,5120]),
    'wkv_scale':('wkv.scale','F8_E8M0',[16,160]),
    'kv_norm':('kv_norm.weight','BF16',[512]),
    'attn_sink':('attn_sink','F32',[64]),
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('output','cached-index'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--cached-header',type=Path)
    p.add_argument('--layer',type=int,default=2)
    a=p.parse_args();import_tensors(a.output,a.cached_index,a.cached_header,SPECS,layer=a.layer)

if __name__=='__main__':main()
