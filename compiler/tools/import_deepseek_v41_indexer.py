"""Import a checkpoint Indexer and its shared query-input projection weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
from import_deepseek_v41_layer0_qkv import MODEL,REVISION,ROOT,INDEX_SHA,byte_range,sha,write_atomic,pinned_config

SPECS={
    'wq_a':('wq_a.weight','F8_E4M3',[1280,5120]),
    'wq_a_scale':('wq_a.scale','F8_E8M0',[40,160]),
    'q_norm':('q_norm.weight','BF16',[1280]),
    'wq_b':('indexer.wq_b.weight','F8_E4M3',[4096,1280]),
    'wq_b_scale':('indexer.wq_b.scale','F8_E8M0',[128,40]),
    'weights_proj':('indexer.weights_proj.weight','BF16',[32,5120]),
    'wk':('indexer.wk.weight','BF16',[128,512]),
    'k_norm':('indexer.k_norm.weight','BF16',[128]),
}

def import_tensors(output,cached_index,cached_header,specs,layer=2,namespace='attn.',layer_root='layers'):
    """Import named tensors; geometry and byte provenance stay checkpoint-derived."""
    output.mkdir(parents=True,exist_ok=True)
    index=cached_index.read_bytes()
    if sha(index)!=INDEX_SHA:raise ValueError('Pinned index checksum mismatch')
    wm=json.loads(index)['weight_map']
    prefix=f'{layer_root}.{layer}.'+namespace
    shard=wm[prefix+next(iter(specs.values()))[0]]
    if cached_header is None:cached_header=output/'shard_header.json'
    if cached_header.exists():header=json.loads(cached_header.read_text())
    else:
        length=struct.unpack('<Q',byte_range(shard,0,7))[0]
        if not 0<length<=16*1024*1024:raise ValueError('Unexpected checkpoint header length')
        header=json.loads(byte_range(shard,8,length+7))
        header.update(_data_start=8+length,_shard=shard)
        write_atomic(cached_header,(json.dumps(header)+'\n').encode())
    if shard!=header['_shard']:raise ValueError('Header belongs to a different shard')
    base=header['_data_start']
    previous=output/'provenance.json'
    cached_tensors={}
    if previous.exists():
        cached=json.loads(previous.read_text())
        if (cached['revision'],cached['layer'],cached['source_url'])!=(REVISION,layer,ROOT+shard):
            raise ValueError('Existing weights belong to another layer or checkpoint')
        cached_tensors=cached['tensors']
    record=dict(model=MODEL,revision=REVISION,layer=layer,source_url=ROOT+shard,tensors=dict(cached_tensors))
    for role,(suffix,dtype,shape) in specs.items():
        name=prefix+suffix;entry=header[name]
        if wm[name]!=shard or entry['dtype']!=dtype or entry['shape']!=shape:raise ValueError('Unexpected '+name)
        start,end=entry['data_offsets'];dest=output/(role+'.bin')
        old=cached_tensors.get(role)
        if old and (old['name']!=name or (dest.exists() and sha(dest.read_bytes())!=old['sha256'])):
            raise ValueError('Existing tensor provenance mismatch for '+role)
        if not dest.exists() or old is None:
            def piece(s):
                size=min(256*1024,end-s);path=output/f'{shard}.{base+s}.{size}.part'
                if path.exists() and path.stat().st_size==size:return path.read_bytes()
                data=byte_range(shard,base+s,base+s+size-1);write_atomic(path,data);return data
            with ThreadPoolExecutor(max_workers=4) as pool:data=b''.join(pool.map(piece,range(start,end,256*1024)))
            write_atomic(dest,data)
        data=dest.read_bytes()
        if len(data)!=end-start:raise ValueError('Tensor byte count mismatch')
        record['tensors'][role]=dict(name=name,shape=shape,dtype=dtype,file=dest.name,bytes=len(data),sha256=sha(data),range_inclusive=[base+start,base+end-1])
        write_atomic(output/'provenance.json',(json.dumps(record,indent=2)+'\n').encode())
        print(role,len(data),flush=True)
    return record

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--cached-index',type=Path,required=True)
    p.add_argument('--cached-header',type=Path)
    p.add_argument('--layer',type=int,default=2,help='Index source layer')
    a=p.parse_args()
    cfg=json.loads(pinned_config())['text_config']
    if a.layer not in cfg['index_source_layer_ids']:raise ValueError('Layer has no Indexer')
    specs={n:s for n,s in SPECS.items() if a.layer in cfg['kv_source_layer_ids'] or n not in ('wk','k_norm')}
    import_tensors(a.output,a.cached_index,a.cached_header,specs,layer=a.layer)

if __name__=='__main__':main()
