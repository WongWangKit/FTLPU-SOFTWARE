"""Real layer-2 ratio-two Compressor: logical IR, independent reference, raw macro.

No Python layout, paging, schedule or device arithmetic is injected. Batch one;
outputs are pre-RoPE latents plus an explicit FP32 pending pair member.
"""
from device_target import sxm_architecture
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import numpy as np

from deepseek_v41_swa_test import Model
from deepseek_v41_qkv_norm_test import run, trace_times
from deepseek_v41_mhc_test import metric
from import_hf_decoder_layer import bf16, read_bf16
from import_deepseek_v41_layer0_qkv import REVISION


def reference(x, wkv, wgate, gamma, start=0, pending=None):
    kv=x.astype('f4') @ wkv.astype('f4').T
    score=x.astype('f4') @ wgate.astype('f4').T
    k,s=kv,score
    if start%2:
        k=np.concatenate([pending[0],kv]);s=np.concatenate([pending[1],score])
    groups=len(k)//2;h=k.shape[1]
    k=k[:groups*2].reshape(groups,2,h);s=s[:groups*2].reshape(groups,2,h)
    weights=np.exp(s-np.max(s,axis=1,keepdims=True)) if groups else s.copy()
    weights=weights/weights.sum(axis=1,keepdims=True) if groups else weights
    pooled=np.sum(k*weights,axis=1)
    narrow=bf16(pooled)
    latent=bf16(narrow/np.sqrt(np.mean(narrow*narrow,axis=-1,keepdims=True)+np.float32(1e-20))*gamma)
    return dict(latent=latent,next_kv=kv[-1:],next_score=score[-1:],kv=kv,score=score,pooled=pooled)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('build-dir','target-config','weights','output-dir'):p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--hidden',type=int,default=5120);p.add_argument('--width',type=int,default=512)
    p.add_argument('--tokens',type=int,default=32);p.add_argument('--start-pos',type=int,default=0)
    p.add_argument('--pending-from',type=Path,help='Use actual pending state exported by a previous device run')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if not (0<a.hidden<=5120 and a.hidden%32==0 and 0<a.width<=512 and a.width%32==0 and a.tokens>0):
        raise ValueError('Positive T, D32 <=5120, H32 <=512 required')
    if a.start_pos<0 or (a.start_pos and a.tokens!=1):raise ValueError('Official continuation is one token per call')
    config=a.target_config.read_bytes();a.target_config=out/'target_config.json';a.target_config.write_bytes(config)
    provenance=json.loads((a.weights/'provenance.json').read_text())
    assert provenance['revision']==REVISION
    params={}
    for role,entry in provenance['tensors'].items():
        path=a.weights/entry['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
        params[role]=read_bf16(path,entry['shape'])
    for role in ('wkv','wgate'):params[role]=params[role][:a.width,:a.hidden]
    params['norm']=params['norm'][:a.width]
    # Absolute token position selects the same fixture in split and unsplit runs.
    rng=np.random.default_rng(411117)
    all_x=bf16(rng.normal(0,.3,size=(a.start_pos+a.tokens,a.hidden)).astype('f4'))
    x=all_x[a.start_pos:]
    pending=[np.zeros((1,a.width),dtype='f4') for _ in range(2)]
    if a.pending_from:
        prior=json.loads((a.pending_from/'summary.json').read_text())
        assert prior['status']=='passed' and prior['pending_valid']
        assert prior['start_pos']+prior['tokens']==a.start_pos
        assert prior['hidden']==a.hidden and prior['width']==a.width
        pending=[np.load(a.pending_from/('actual.next_'+n+'.npy')) for n in ('kv','score')]
    elif a.start_pos%2:raise ValueError('Odd start needs actual device state from --pending-from')
    gold=reference(x,params['wkv'],params['wgate'],params['norm'],a.start_pos,pending)
    model=Model(out,quantize_activation=False);model.input('x',x)
    for role in ('wkv','wgate','norm'):model.input(role,params[role])
    for name,value in zip(('pending_kv','pending_score'),pending):model.input(name,value,'f32')
    names=['latent','next_kv','next_score','kv','score','pooled']
    types=['bf16','f32','f32','f32','f32','f32']
    for n,d in zip(names,types):model.types[n]=model.ty(gold[n].shape,d)
    args=['x','wkv','wgate','norm','pending_kv','pending_score']
    model.ops.append(', '.join('%'+n for n in names)+' = "ftlpu.kernel.csa_compressor"('+
        ','.join('%'+n for n in args)+') {start_pos='+str(a.start_pos)+':i64,epsilon=1.000000e-20:f32,'+
        'ftlpu.logical_name="compressor"} : ('+','.join(model.types[n] for n in args)+') -> ('+
        ','.join(model.types[n] for n in names)+')')
    exported=[n for n in names if gold[n].size]
    model.write(exported)
    kernel=out/'kernel.mlir';kernel.write_text(kernel.read_text().replace('module attributes {','module attributes {ftlpu.native_output_pieces=true,',1))
    for n in names:np.save(out/(n+'.expected.npy'),gold[n])
    limits=dict(projection_relative_l2=1e-5,pool_relative_l2=.003,latent_relative_l2=.01,latent_cosine=.9999)
    record=dict(status='preparing',scope='standalone layer2 Compressor, pre-RoPE; no Indexer, attention or FFN',
        model=provenance['model'],revision=REVISION,layer=2,batch=1,tokens=a.tokens,hidden=a.hidden,width=a.width,
        start_pos=a.start_pos,pending_valid=bool((a.start_pos+a.tokens)%2),compression_ratio=2,
        real_full_shape=a.hidden==5120 and a.width==512,raw_macro=True,limits=limits,
        precision='Checkpoint BF16 weights and BF16 input; MXM BF16 products with FP32 accumulation; FP32 scores, pooling and pending state; BF16 RNE before shared RMSNorm and at latent output',
        external_memory=json.loads(config)['external_memory'],outputs=exported,command=[sys.executable,*sys.argv],
        pending_from=str(a.pending_from.resolve()) if a.pending_from else None)
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture(a.target_config),FTLPU_GRAPH_PROGRESS='1',FTLPU_SESSION_PROGRESS='1')
    ext='.exe' if os.name=='nt' else '';exe=lambda area,name:a.build_dir.resolve()/area/(name+ext)
    try:
        run([exe('compiler','ftlpu-compile'),'--input',kernel,'--input-stage','kernel','--target-config',a.target_config,
             '--icu-compression','raw-macro','--output',out/'program.ftlpu'],out/'compile.log',env)
        plan=json.loads((out/'graph_plan.json').read_text())
        assert 'distributed16' not in json.dumps(plan)
        record['structure']=dict(nodes=len(plan['nodes']),native_output_archive_copies=plan['native_output_archive_copies'],
            mem_transport_vectors=sum(t['vectors'] for t in plan['linker_mem_transports']),
            node_names=[n['name'] for n in plan['nodes']])
        record['signatures']={n:hashlib.sha256(path.read_bytes()).hexdigest() for n,path in dict(
            compiler=exe('compiler','ftlpu-compile'),runner=exe('runtime','compiled_stage_file_runner'),
            target=a.target_config,kernel=kernel,program=out/'program.ftlpu').items()}
        record['status']='compiled_only'
        if a.prepare_only:return
        record['status']='executing';(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        run([exe('runtime','compiled_stage_file_runner'),out/'program.ftlpu',out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
             '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        actual={}
        for i,n in enumerate(exported):
            path=out/f'actual.{i}.bin';shape=gold[n].shape
            actual[n]=read_bf16(path,shape) if n=='latent' else np.fromfile(path,'<f4').reshape(shape)
            np.save(out/('actual.'+n+'.npy'),actual[n])
        metrics={n:metric(v,gold[n]) for n,v in actual.items()}
        stats=dict(re.findall(r'(\w+)=(\d+)',(out/'execution.log').read_text().splitlines()[-1]))
        record.update(metrics=metrics,runtime=stats,timing=trace_times(out/'runtime.pipeline.csv'))
        record['timing']['weight_page_runtime_wait_cycles']=int(stats.get('weight_page_runtime_wait_cycles',0))
        assert stats['host_operations']=='0'
        assert all(m['finite'] for m in metrics.values())
        for n in ('kv','score','next_kv','next_score'):assert metrics[n]['relative_l2']<limits['projection_relative_l2'],(n,metrics[n])
        if 'latent' in metrics:
            assert metrics['pooled']['relative_l2']<limits['pool_relative_l2'],metrics['pooled']
            assert metrics['latent']['relative_l2']<limits['latent_relative_l2'] and metrics['latent']['cosine']>limits['latent_cosine'],metrics['latent']
            if a.start_pos%2:
                unsplit=reference(all_x,params['wkv'],params['wgate'],params['norm'])
                end_to_end=metric(actual['latent'],unsplit['latent'][-1:])
                record['continuation_vs_unsplit_reference']=end_to_end
                assert end_to_end['relative_l2']<limits['latent_relative_l2'] and end_to_end['cosine']>limits['latent_cosine'],end_to_end
        if record['pending_valid']:
            assert np.array_equal(actual['next_kv'],actual['kv'][-1:]) and np.array_equal(actual['next_score'],actual['score'][-1:])
        record['status']='passed'
    except Exception as error:
        record.update(status='failed',error=str(error));raise
    finally:
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps({k:record[k] for k in ('status','metrics','timing','error') if k in record},indent=2),flush=True)


if __name__=='__main__':main()
