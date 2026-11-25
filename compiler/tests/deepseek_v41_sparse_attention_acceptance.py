"""Read-only acceptance of completed staged device attention runs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();r=a.root
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    cases={n:json.loads((r/n/'summary.json').read_text()) for n in ('qkv','core','pruning','pruning_changed_scores')}
    planar_graphs=0
    for n,s in cases.items():
        assert s['status']=='passed',(n,s.get('error'))
        assert (r/n/'runtime.pipeline.csv').stat().st_size>0
        parser=json.loads((r/n/'pipeline_parser_validation.json').read_text())
        assert parser['status']=='passed' and parser['sha256']==sha(r/n/'runtime.pipeline.csv')
        assert (r/n/'runtime_icu_programs').is_dir()
        assert int(s['runtime']['host_operations'])==0
        graphs=[r/n/'graph_plan.json'] if n=='qkv' else list((r/n).glob('*/graph_plan.json'))
        for path in graphs:
            text=path.read_text();assert 'distributed16' not in text and 'distributed_16' not in text
            planar_graphs+=1
    ma=json.loads((r/'pruning/compiled_manifest.json').read_text());mb=json.loads((r/'pruning_changed_scores/compiled_manifest.json').read_text())
    assert ma['programs']==mb['programs'] and ma['scores_sha256']!=mb['scores_sha256']
    for n in ('pruning','pruning_changed_scores','core'):
        manifest=json.loads((r/n/'compiled_manifest.json').read_text())
        for path,digest in manifest['programs'].items():assert sha(r/n/path)==digest
        assert cases[n]['address_check']['passed'] and cases[n]['selection']['passed']
    ia=np.load(r/'pruning/actual.indices.npy');ib=np.load(r/'pruning_changed_scores/actual.indices.npy')
    changed_indices=np.any(ia!=ib,axis=1)
    oa=np.load(r/'pruning/actual.context.npy');ob=np.load(r/'pruning_changed_scores/actual.context.npy')
    changed_context=np.any(oa!=ob,axis=(1,2))
    assert changed_indices.any() and np.all(changed_context[changed_indices])
    core=cases['core'];assert core['tokens']==32 and core['heads']==64 and core['width']==512 and core['topk']==512
    for path,digest in core['device_fixture_sha256'].items():assert sha(Path(path))==digest
    result=dict(status='passed',scope='separate device Q/KV and staged TopK/C2C/shared-attention core; no full decoder/model claim',
        cases={n:dict(metrics=s['metrics'],timing=s['timing']) for n,s in cases.items()},
        dynamic_selection=dict(identical_instruction_programs=True,changed_scores=True,
            changed_index_queries=int(changed_indices.sum()),changed_context_queries=int(changed_context.sum()),queries=len(ia)),
        real_case_note='C16 <= K512 selects all causally visible global rows; actual pruning checked separately with C17 > K6',
        precision_difference=core['global_fp4_difference'],
        planar_graphs_checked=planar_graphs,
        index_boundary='CPU address-only conversion approved; CPU wall time separate from simulated device cycles')
    (r/'acceptance.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['dynamic_selection']))

if __name__=='__main__':main()
