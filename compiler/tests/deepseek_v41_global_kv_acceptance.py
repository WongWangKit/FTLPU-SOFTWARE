"""Audit actual cache handoffs and same-input optimization; no device lowering."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from import_hf_decoder_layer import read_bf16
from deepseek_v41_global_kv_test import same_bits,official_global_fp4_qdq


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('case',type=Path);a=p.parse_args()
    root=a.case;sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();cases={}
    for name,part in [('prefill',''),('pending','token32'),('append','token33'),
                      ('smoke','smoke'),('smoke_append','smoke_append'),('full_replace','full_replace')]:
        folder=root/part;s=json.loads((folder/'summary.json').read_text());assert s['status']=='passed'
        assert s['raw_macro'] and s['runtime']['host_operations']=='0'
        assert (folder/'actual.runtime.ftlpu').stat().st_size and (folder/'runtime_icu_programs/index.csv').stat().st_size
        before=read_bf16(folder/'prior_cache.bin',(s['capacity'],512));after=np.load(folder/'actual.cache.npy')
        first,count=s['update_offset'],s['update_rows'];mask=np.ones(s['capacity'],dtype=bool);mask[first:first+count]=False
        assert same_bits(before[mask],after[mask]),name
        if count:
            global_kv=np.load(folder/'actual.global_kv.npy');latent=np.load(folder/'actual.latent.npy')
            assert same_bits(global_kv[:,:448],latent[:,:448])
            assert same_bits(after[first:first+count],global_kv)
        if s['pending_valid']:
            for n in ('kv','score'):assert same_bits(np.load(folder/('actual.next_'+n+'.npy')),np.load(folder/('actual.'+n+'.npy'))[-1:])
        if s['previous']:
            prev=Path(s['previous']);assert same_bits(before,np.load(prev/'actual.cache.npy'))
            if s['start_pos']%2:
                for n in ('kv','score'):
                    value=np.fromfile(folder/('pending_'+n+'.bin'),'<f4').reshape(1,512)
                    assert same_bits(value,np.load(prev/('actual.next_'+n+'.npy')))
        cases[name]=dict(status='passed',summary=str(folder/'summary.json'),cache_sha256=sha(folder/'actual.cache.npy'),
                         timing=s['timing'],cache_rows=s['valid_cache_rows'],structure=s['structure'])
    baseline=json.loads((root/'before_padding_reuse.summary.json').read_text());current=json.loads((root/'summary.json').read_text())
    assert baseline['signatures']['target']==current['signatures']['target'] and baseline['signatures']['kernel']==current['signatures']['kernel']
    assert all(sha(root/n)==h for n,h in baseline['output_sha256'].items()),'Optimization changed output bits'
    comparison=dict(status='passed',same_target=True,same_logical_kernel=True,all_outputs_bitwise_identical=True,
        before=baseline['timing'],after=current['timing'],before_structure=baseline['structure'],after_structure=current['structure'])
    (root/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    for part in ['', 'token32','token33']:
        folder=root/part;check=json.loads((folder/'pipeline_parser_validation.json').read_text())
        assert check['status']=='passed' and check['sha256']==sha(folder/'runtime.pipeline.csv')
    small=np.array([[6,.25,.75,1.25,1.75,2.5,3.5,5,-6,-.25,-.75,-1.25,-1.75,-2.5,-3.5,-5]],dtype='f4')
    expected=np.array([[6,0,1,1,2,2,4,4,-6,0,-1,-1,-2,-2,-4,-4]],dtype='f4')
    np.testing.assert_array_equal(official_global_fp4_qdq(small),expected)
    np.testing.assert_array_equal(official_global_fp4_qdq(np.zeros((1,16),'f4')),np.zeros((1,16),'f4'))
    verifier=json.loads((root/'verifier/summary.json').read_text());assert verifier['status']=='passed'
    record=dict(status='passed',cases=cases,comparison=comparison,fp4_reference_checks='midpoint/ties-to-even/sign/zero passed',
        fp4_comparison=current['fp4_comparison'],verifier=verifier,
        scope='Functional BF16 Global KV cache; actual C2C handoff; no internal ModelSession state paging, Indexer integration or sparse attention')
    (root/'acceptance.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))


if __name__=='__main__':main()
