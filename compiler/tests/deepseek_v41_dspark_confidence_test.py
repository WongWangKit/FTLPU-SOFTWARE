"""DSpark confidence logits for five draft positions, with checkpoint BF16 weights."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from deepseek_v41_indexer_test import execute
from deepseek_v41_swa_test import Model
from import_deepseek_v41_layer0_qkv import pinned_config,REVISION
from import_hf_decoder_layer import bf16,read_bf16


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('build-dir','target-config','weights','output-dir'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(pinned_config())['text_config']
    rows,hidden,rank=cfg['dspark_block_size'],cfg['hidden_size'],cfg['dspark_markov_rank']
    width=hidden+rank
    meta=json.loads((a.weights/'provenance.json').read_text());entry=meta['tensors']['weight'];path=a.weights/entry['file']
    assert meta['revision']==REVISION and entry['name']==f"mtp.{cfg['num_nextn_predict_layers']-1}.confidence_head.proj.weight"
    assert entry['dtype']=='BF16' and entry['shape']==[1,width] and hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
    w=read_bf16(path,(1,width))
    rng=np.random.default_rng(41052)
    x=bf16(rng.normal(0,0.3,(rows,hidden)).astype('f4'))
    markov=bf16(rng.normal(0,0.5,(rows,rank)).astype('f4'))
    model=Model(out,False)
    model.input('hidden',x);model.input('markov',markov);model.input('weight',w)
    sources=[];indices=[]
    for t in range(rows):
        sources.extend([0]*hidden+[1]*rank)
        indices.extend(range(t*hidden,(t+1)*hidden));indices.extend(range(t*rank,(t+1)*rank))
    def attr(ind):return 'array<i64:'+','.join(map(str,ind))+'>'
    joined=model.op('features','indexed_view',['hidden','markov'],(rows,width),'sources='+attr(sources)+',indices='+attr(indices),generic=True)
    column=model.op('column','transpose',['weight'],(width,1),'permutation=array<i64:1,0>',generic=True)
    model.op('confidence','matmul',[joined,column],(rows,1),f'm={rows}:i64,n=1:i64,k={width}:i64,unit="MXM",rhs_scale=1.0:f32,mxm_precision="bf16"','f32',True)
    reference=x.astype('f8')@w[:,:hidden].astype('f8').T+markov.astype('f8')@w[:,hidden:].astype('f8').T
    rec,actual=execute(a,model,['confidence'],{'confidence':reference},{'confidence':'f32'},
        'Final DSpark confidence projection from independent BF16 hidden and Markov embeddings',
        dict(tokens=rows,precision='BF16 checkpoint weight and inputs, FP32 products/accumulation and confidence logits',
             limits=dict(rtol=1e-4,atol=1e-4),weight_sha256=entry['sha256']),export_columns=False)
    try:
        np.testing.assert_allclose(actual['confidence'],reference,rtol=1e-4,atol=1e-4)
        rec['status']='passed'
    except Exception as exc:
        rec.update(status='failed',error=str(exc))
        raise
    finally:
        (out/'summary.json').write_text(json.dumps(rec,indent=2)+'\n')


if __name__=='__main__':main()
