"""Offline approved BF16 embedding deployment format and independent lookup reference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from deepseek_v41_qkv_reference import E4M3FN
from import_hf_decoder_layer import bf16_bits


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--lookup-dir',type=Path,required=True)
    p.add_argument('--indexed',action='store_true',help='Emit a device indexed-DMA binding in table_input.indexed.txt')
    a=p.parse_args();root=a.lookup_dir;source=root/'table_fp8';out=root/'table_bf16';out.mkdir(exist_ok=True)
    meta=json.loads((source/'provenance.json').read_text())
    for name,digest in meta['sha256'].items():assert hashlib.sha256((source/name).read_bytes()).hexdigest()==digest
    rowids=np.fromfile(source/'rows.u64.bin',dtype='<u8')
    weights=np.fromfile(source/'weight.rows.bin',dtype='u1').reshape(-1,256)
    scales=np.fromfile(source/'scale.rows.bin',dtype='u1').reshape(-1,8)
    assert weights.shape[0]==len(rowids)==len(scales) and np.all(scales<255)
    floats=(E4M3FN[weights].reshape(-1,8,32)*np.exp2(scales.astype('i4')-127).astype('f4')[:,:,None]).reshape(-1,256)
    assert np.isfinite(floats).all()
    bits=bf16_bits(floats)
    planar=np.concatenate([(bits&255).astype('u1'),(bits>>8).astype('u1')],axis=1)
    planar.tofile(out/'rows.planar.bf16.bin');rowids.tofile(out/'rows.u64.bin')
    expected_ids=np.fromfile(root/'hash.expected.u64.bin',dtype='<u8')
    actual_ids=np.fromfile(root/'hash.actual.u64.bin',dtype='<u8')
    assert np.array_equal(expected_ids,actual_ids)
    pos=np.searchsorted(rowids,expected_ids);assert np.array_equal(rowids[pos],expected_ids)
    # Reference only. This gathered payload is never passed to the device runner.
    bits[pos].reshape(32,6144).tofile(root/'lookup.expected.bf16.bin')
    base=1<<40;stride=512
    manifest='BF16_ROW_TABLE_V1\n'+f'{base} {meta["table_rows"]} 256 {stride}\n'
    manifest+='hash.actual.u64.bin\ntable_bf16/rows.u64.bin\ntable_bf16/rows.planar.bf16.bin\n'
    (root/'table_input.txt').write_text(manifest)
    if a.indexed:
        ids_base=base+meta['table_rows']*stride
        indexed='BF16_ROW_TABLE_INDEXED_V1\n'+f'{base} {meta["table_rows"]} 256 {stride} {ids_base}\n'
        indexed+='hash.actual.u64.bin\ntable_bf16/rows.u64.bin\ntable_bf16/rows.planar.bf16.bin\n'
        (root/'table_input.indexed.txt').write_text(indexed)
    record=dict(approved_format='offline BF16 decode, no runtime host dequant/gather',table_rows=meta['table_rows'],
        row_elements=256,row_stride_bytes=stride,full_table_bytes=meta['table_rows']*stride,ddr_base=base,
        fixture_resident_rows=len(rowids),fixture_is_sparse=True,source=meta,
        sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['rows.u64.bin','rows.planar.bf16.bin']})
    (out/'provenance.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:record[k] for k in ['full_table_bytes','fixture_resident_rows','ddr_base']}))


if __name__=='__main__':main()
