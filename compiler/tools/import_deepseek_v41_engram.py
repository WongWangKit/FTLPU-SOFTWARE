"""Import real layer-1 Engram weights and lookup rows for a compute-only fixture.

Compressed IDs are explicit synthetic inputs. This does not test the tokenizer
mapping or implement device lookup; it supplies real table values to the device.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import struct
import numpy as np
from sympy import nextprime
from import_deepseek_v41_layer0_qkv import ROOT, REVISION, MODEL, INDEX_SHA, byte_range, sha, write_atomic
from deepseek_v41_qkv_reference import E4M3FN
from import_hf_decoder_layer import bf16_bits


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--cached-index',type=Path,required=True)
    ap.add_argument('--layer',type=int,default=1)
    ap.add_argument('--parameters-only',action='store_true',
                    help='Import Engram compute weights; import actual token table rows separately')
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.parameters_only:
        from import_deepseek_v41_indexer import import_tensors
        from import_deepseek_v41_layer0_qkv import pinned_config
        cfg=json.loads(pinned_config())['text_config']
        if a.layer not in cfg['engram_layer_ids']:ap.error('layer has no Engram')
        d=cfg['hidden_size']
        specs={'wkv':('wkv.weight','F8_E4M3',[5*d,6144]),
               'wkv_scale':('wkv.scale','F8_E8M0',[5*d//32,192]),
               'q_weight':('q_weight','BF16',[4,d]),'k_weight':('k_weight','BF16',[4,d])}
        import_tensors(a.output,a.cached_index,None,specs,a.layer,'engram.')
        return
    if a.layer!=1:ap.error('Use --parameters-only with the token-ID row importer for this layer')
    raw=a.cached_index.read_bytes();assert sha(raw)==INDEX_SHA
    wm=json.loads(raw)['weight_map'];shard=wm['layers.1.engram.wkv.weight']
    hp=a.output/'shard_header.json'
    if hp.exists(): header=json.loads(hp.read_text());base=header.pop('_data_start')
    else:
        n=struct.unpack('<Q',byte_range(shard,0,7))[0]
        assert n<16*1024*1024
        header=json.loads(byte_range(shard,8,n+7));base=n+8
        hp.write_text(json.dumps(dict(header,_data_start=base)))
    result=dict(model=MODEL,revision=REVISION,layer=1,scope='real weights and table rows; synthetic compressed-ID fixture, no device hash/lookup',tensors={})
    for role,suffix in [('wkv','wkv.weight'),('wkv_scale','wkv.scale'),('q_weight','q_weight'),('k_weight','k_weight')]:
        name='layers.1.engram.'+suffix;entry=header[name];assert wm[name]==shard
        start,end=entry['data_offsets'];dest=a.output/(role+'.bin')
        if not dest.exists():
            chunk=256*1024;pieces=list(range(start,end,chunk))
            def piece(s):
                cached=a.output/(role+'.part'+str(s-start))
                expected=min(chunk,end-s)
                if cached.exists() and cached.stat().st_size==expected:return cached.read_bytes()
                data=byte_range(shard,base+s,base+min(s+chunk,end)-1)
                write_atomic(cached,data);return data
            with ThreadPoolExecutor(max_workers=4) as pool:
                data=b''.join(pool.map(piece,pieces))
            write_atomic(dest,data)
        data=dest.read_bytes();assert len(data)==end-start
        result['tensors'][role]=dict(name=name,shape=entry['shape'],dtype=entry['dtype'],file=dest.name,sha256=sha(data),bytes=len(data),range_inclusive=[base+start,base+end-1])
        print(role,entry['dtype'],entry['shape'],len(data),flush=True)
        write_atomic(a.output/'provenance.json',(json.dumps(result,indent=2)+'\n').encode())
    # Official layer-specific n-gram hash arithmetic on supplied compressed IDs.
    rng=np.random.default_rng(10007)
    bound=(np.iinfo(np.int64).max//99092)//2
    multipliers=rng.integers(0,bound,size=4,dtype=np.int64)*2+1
    primes=[];q=15999999
    for _ in range(24):q=int(nextprime(q));primes.append(q)
    offsets=np.cumsum([0]+primes[:-1]);ids=np.tile(np.array([100,200,300,400],dtype='i8'),8)
    hashes=[]
    for t in range(32):
        prior=np.array([ids[t-j] if t>=j else 0 for j in range(4)],dtype='i8')
        products=prior*multipliers;rolling=products[0];row=[]
        for j in range(1,4):
            rolling=np.bitwise_xor(rolling,products[j])
            row.extend(int(rolling%primes[(j-1)*8+k]+offsets[(j-1)*8+k]) for k in range(8))
        hashes.append(row)
    indices=np.array(hashes,dtype='i8');unique=sorted(set(indices.ravel().tolist()))
    def getrow(index):
        parts=[]
        for suffix,width in [('embed.weight',256),('embed.scale',8)]:
            name='layers.1.engram.'+suffix;entry=header[name];assert wm[name]==shard
            start=entry['data_offsets'][0]+index*width;dest=a.output/(suffix+'.row'+str(index)+'.bin')
            if not dest.exists():write_atomic(dest,byte_range(shard,base+start,base+start+width-1))
            parts.append(dest.read_bytes())
        return index,parts
    with ThreadPoolExecutor(max_workers=4) as pool: rows=dict(pool.map(getrow,unique))
    embedded=[]
    for line in indices:
        vals=[]
        for index in line:
            w,s=rows[int(index)];sc=np.exp2(np.frombuffer(s,'u1').astype('i4')-127).astype('f4')
            vals.append((E4M3FN[np.frombuffer(w,'u1')].reshape(8,32)*sc[:,None]).reshape(256))
        embedded.append(np.concatenate(vals))
    bits=bf16_bits(np.array(embedded,dtype='f4'));write_atomic(a.output/'lookup.bf16.bin',bits.tobytes())
    np.save(a.output/'lookup_indices.npy',indices)
    result['lookup']=dict(shape=[32,6144],file='lookup.bf16.bin',sha256=sha(bits.tobytes()),unique_rows=len(unique),synthetic_compressed_ids=ids.tolist(),fixture_pad_compressed_id=0,device_lookup=False)
    result['source_url']=ROOT+shard
    write_atomic(a.output/'provenance.json',(json.dumps(result,indent=2)+'\n').encode())


if __name__=='__main__':main()
