"""Import only requested real FP8 table rows; no runtime hash/layout/scheduling."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from import_deepseek_v41_layer0_qkv import MODEL, REVISION, byte_range, write_atomic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--lookup-dir',type=Path,required=True)
    a=p.parse_args();root=a.lookup_dir;out=root/'table_fp8';out.mkdir(parents=True,exist_ok=True)
    rows=np.unique(np.fromfile(root/'hash.actual.u64.bin',dtype='<u8'))
    header=json.loads((a.weights/'shard_header.json').read_text());base=header['_data_start']
    meta=json.loads((a.weights/'provenance.json').read_text())
    assert meta['model']==MODEL and meta['revision']==REVISION
    shard=meta['source_url'].split('/')[-1]
    lookup=json.loads((root/'hash_metadata.json').read_text())
    layer=meta['layer'];prefix=f'layers.{layer}.engram.embed.'
    assert lookup['revision']==REVISION and lookup['layer']==layer
    weights=header[prefix+'weight'];scales=header[prefix+'scale']
    assert weights['shape']==[lookup['table_rows'],256] and scales['shape']==[lookup['table_rows'],8]
    assert weights['dtype']=='F8_E4M3' and scales['dtype']=='F8_E8M0' and np.all(rows<lookup['table_rows'])
    def fetch(row):
        payload=[]
        for suffix,entry,width in [('embed.weight',weights,256),('embed.scale',scales,8)]:
            start=base+entry['data_offsets'][0]+int(row)*width
            name=suffix+'.row'+str(row)+'.bin';path=out/name;old=a.weights/name
            if not path.exists():write_atomic(path,old.read_bytes() if old.exists() else byte_range(shard,start,start+width-1))
            raw=path.read_bytes()
            if len(raw)!=width:raise ValueError('cached row size mismatch: '+str(path))
            payload.append(raw)
        return payload
    with ThreadPoolExecutor(max_workers=4) as pool:payload=list(pool.map(fetch,rows.tolist()))
    rows.astype('<u8').tofile(out/'rows.u64.bin')
    write_atomic(out/'weight.rows.bin',b''.join(x[0] for x in payload))
    write_atomic(out/'scale.rows.bin',b''.join(x[1] for x in payload))
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    record=dict(model=MODEL,revision=REVISION,layer=layer,format='unaltered E4M3FN rows and per-32 E8M0 scales',
        table_rows=weights['shape'][0],row_values=256,scales_per_row=8,resident_fixture_rows=len(rows),
        source_shard=shard,source_weight_start=base+weights['data_offsets'][0],source_scale_start=base+scales['data_offsets'][0],
        sha256={n:sha(out/n) for n in ['rows.u64.bin','weight.rows.bin','scale.rows.bin']})
    write_atomic(out/'provenance.json',(json.dumps(record,indent=2)+'\n').encode())
    print(json.dumps(record))


if __name__=='__main__':main()
