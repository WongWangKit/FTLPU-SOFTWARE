"""Import official immutable hash metadata and independent token-ID test vectors.

No physical layout, DMA instructions, or device scheduling is generated here.
Run-time hash and address generation live in the C++ host runtime.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import numpy as np


def hash_reference(ids, token_map, pad_id, multipliers, primes, mask=None):
    """Independent vectorized reference following official lookback blocking."""
    ids=np.asarray(ids,dtype=np.int64)
    compressed=np.asarray(token_map,dtype=np.int64)[ids]
    if mask is not None:compressed=np.where(mask,compressed,-1)
    positions=np.arange(len(ids));blocked=np.zeros(len(ids),dtype=bool);tokens=[]
    for shift in range(len(multipliers)):
        source=compressed[np.maximum(positions-shift,0)]
        blocked=blocked | (positions<shift) | (source==-1)
        tokens.append(np.where(blocked,pad_id,source))
    products=np.stack(tokens,axis=-1)*np.asarray(multipliers,dtype=np.int64)
    rolling=products[:,0];outputs=[]
    for shift in range(1,len(multipliers)):
        rolling=np.bitwise_xor(rolling,products[:,shift])
        outputs.append(rolling[:,None]%np.asarray(primes[shift-1],dtype=np.int64))
    sizes=np.asarray(primes,dtype=np.int64).ravel()
    return np.concatenate(outputs,axis=1)+np.cumsum(np.r_[0,sizes[:-1]])


def main():
    # Replaying a prepared lookup only needs hash_reference and NumPy.
    from sympy import nextprime
    from tokenizers import Tokenizer
    from import_deepseek_v41_layer0_qkv import MODEL, REVISION, fetch, pinned_config, write_atomic

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--layer',type=int,default=1)
    a=p.parse_args();out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    source=a.reference_dir/'engram.py'; tokenizer_path=a.reference_dir/'tokenizer.json'
    a.reference_dir.mkdir(parents=True,exist_ok=True)
    if not source.exists():write_atomic(source,fetch('inference/engram.py',1024*1024))
    if not tokenizer_path.exists():write_atomic(tokenizer_path,fetch('tokenizer.json',16*1024*1024))
    # Execute only the reviewed, pure tokenizer-map import function. Avoid
    # importing torch just to build immutable checkpoint metadata.
    tree=ast.parse(source.read_text(encoding='utf-8'))
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build_compressed_token_map')
    namespace={};exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
    class Adapter:
        backend_tokenizer=Tokenizer.from_file(str(tokenizer_path))
        def __len__(self):return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)
    tokenizer=Adapter();token_map,size=namespace['build_compressed_token_map'](tokenizer)
    assert size==99092,(size,99092)
    cfg=json.loads(pinned_config())['text_config']
    pad_token=cfg['engram_pad_token_id'];pad_id=token_map[pad_token]
    layers=cfg['engram_layer_ids'];seen=set();layer_primes={}
    if a.layer not in layers:p.error('Layer has no Engram table')
    for layer in layers:
        per=[]
        for _ in range(3):
            current=15999999;heads=[]
            for _ in range(8):
                current=int(nextprime(current))
                while current in seen:current=int(nextprime(current))
                heads.append(current);seen.add(current)
            per.append(heads)
        layer_primes[layer]=per
    bound=(np.iinfo(np.int64).max//size)//2
    multiplier=(np.random.default_rng(10007*a.layer).integers(0,bound,size=4,dtype=np.int64)*2+1).tolist()
    primes=layer_primes[a.layer];rows=sum(sum(x) for x in primes)
    assert rows==cfg['engram_num_embeddings'][layers.index(a.layer)]
    prompt=('The small language model reads the same words twice. '
            'A blue bird rests beside the quiet river. ')*8
    ids=tokenizer.backend_tokenizer.encode(prompt,add_special_tokens=False).ids[:32]
    assert len(ids)==32
    expected=hash_reference(ids,token_map,pad_id,multiplier,primes)
    mask=np.ones(32,dtype=np.uint8);mask[[0,7,8,21]]=0
    masked=hash_reference(ids,token_map,pad_id,multiplier,primes,mask)
    header=[len(token_map),size,pad_token,8,4]
    values=[*header,*multiplier,*np.asarray(primes).ravel().tolist(),*token_map]
    (out/'hash_config.txt').write_text(' '.join(map(str,values))+'\n')
    (out/'token_ids.txt').write_text(' '.join(map(str,ids))+'\n')
    (out/'token_mask.txt').write_text(' '.join(map(str,mask))+'\n')
    expected.astype('<u8').tofile(out/'hash.expected.u64.bin')
    masked.astype('<u8').tofile(out/'hash_masked.expected.u64.bin')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    info=dict(model=MODEL,revision=REVISION,layer=a.layer,batch=1,seq_len=32,prompt=prompt,
        token_ids=ids,compressed_vocab_size=size,pad_token_id=pad_token,pad_compressed_id=pad_id,
        table_rows=rows,head_dim=256,hash_columns=24,multipliers=multiplier,primes=primes,
        unique_rows=len(np.unique(expected)),source_sha256={p.name:sha(p) for p in [source,tokenizer_path]},
        fixture_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.bin','.txt')})
    (out/'hash_metadata.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps({k:info[k] for k in ['seq_len','compressed_vocab_size','pad_compressed_id','table_rows','unique_rows']}))


if __name__=='__main__':main()
