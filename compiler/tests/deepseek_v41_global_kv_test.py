"""Real ratio-2 owner Compressor -> RoPE -> functional BF16 Global KV cache.

Python defines logical tensors, fixtures and independent references only.
Cache and pending state from earlier calls are actual C2C device outputs.
No host quantization or reference result enters the device execution.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from deepseek_v41_swa_test import Model
from deepseek_v41_compressor_test import reference
from deepseek_v41_indexer_test import execute,rotary
from deepseek_v41_mhc_test import metric
from deepseek_v41_qkv_reference import E4M3FN,encode_fp8,REVISION,CONFIG_SHA
from import_hf_decoder_layer import bf16,read_bf16


def same_bits(a,b):
    return a.shape==b.shape and np.array_equal(a.view('<u4'),b.view('<u4'))


def official_global_fp4_qdq(x):
    """Official group16 E2M1 with E4M3FN scales, returned as BF16 values."""
    blocks=x.astype('f4').reshape(-1,16)
    maximum=np.maximum(np.max(abs(blocks),axis=1,keepdims=True),np.float32(6*2**-9))
    scale=E4M3FN[encode_fp8(maximum/np.float32(6))]
    v=np.clip(blocks/scale,-6,6)
    levels=np.array([0,.5,1,1.5,2,3,4,6],dtype='f4')
    distance=abs(abs(v)[...,None]-levels)
    index=distance.argmin(-1);right=np.minimum(index+1,7)
    tie=np.take_along_axis(distance,index[...,None],-1)[...,0]==np.take_along_axis(distance,right[...,None],-1)[...,0]
    index=np.where(tie & (index%2==1),right,index)
    return bf16(np.copysign(levels[index],v)*scale).reshape(x.shape)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('build-dir','target-config','weights','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--tokens',type=int,default=32)
    p.add_argument('--hidden',type=int,default=5120)
    p.add_argument('--capacity',type=int,default=32)
    p.add_argument('--start-pos',type=int,default=0)
    p.add_argument('--previous',type=Path)
    p.add_argument('--prefill-input',type=Path,help='BF16-valued logical activation (.npy) from the attention input RMSNorm')
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.hidden<32 or a.hidden>5120 or a.hidden%32 or a.tokens<1 or a.capacity<1:
        raise ValueError('Positive T/capacity and D32 <=5120 required; full KV width is 512')
    if a.start_pos<0 or (a.start_pos and a.tokens!=1) or bool(a.start_pos)!=bool(a.previous):
        raise ValueError('Fresh prefill or official one-token continuation with --previous required')
    end=a.start_pos+a.tokens;groups=end//2-a.start_pos//2
    if end//2>a.capacity:raise ValueError('Global KV cache capacity exceeded')
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    provenance=json.loads((a.weights/'provenance.json').read_text())
    layer=provenance['layer']
    assert provenance['revision']==REVISION
    weights={}
    for role,item in provenance['tensors'].items():
        assert item['name']==f'layers.{layer}.attn.compressor.{role}.weight'
        assert item['shape']==([512] if role=='norm' else [512,5120]) and item['dtype']=='BF16'
        path=a.weights/item['file'];assert sha(path)==item['sha256']
        weights[role]=read_bf16(path,item['shape'])
    for role in ('wkv','wgate'):weights[role]=weights[role][:,:a.hidden]
    config_path=Path(__file__).resolve().parents[2]/'results/deepseek_v41_flash_assessment/official_config.json'
    assert sha(config_path)==CONFIG_SHA
    cfg=json.loads(config_path.read_text())['text_config'];yarn=cfg['rope_scaling']
    assert layer in cfg['kv_source_layer_ids'] and cfg['compress_ratios'][layer]==2
    assert cfg['head_dim']==512 and cfg['qk_rope_head_dim']==64
    options=dict(theta=cfg['compress_rope_theta'],original=yarn['original_max_position_embeddings'],
        factor=yarn['factor'],beta_fast=yarn['beta_fast'],beta_slow=yarn['beta_slow'])
    all_x=bf16(np.random.default_rng(411117).normal(0,.3,size=(end,a.hidden)).astype('f4'))
    if a.prefill_input:
        all_x=np.load(a.prefill_input,allow_pickle=False)
        if a.start_pos or all_x.shape!=(end,a.hidden) or not np.isfinite(all_x).all() or not np.array_equal(all_x,bf16(all_x)):
            raise ValueError('Expected a complete fresh prefill BF16 input')
    x=all_x[a.start_pos:]
    # Nonzero guards expose accidental changes outside the live update range.
    cache=bf16(np.random.default_rng(411119).normal(0,.2,size=(a.capacity,512)).astype('f4'))
    pending=[np.zeros((1,512),dtype='f4') for _ in range(2)]
    if a.previous:
        prev=json.loads((a.previous/'summary.json').read_text())
        assert prev['status']=='passed' and prev['start_pos']+prev['tokens']==a.start_pos
        assert prev['hidden']==a.hidden and prev['capacity']==a.capacity
        assert prev['signatures']['target']==sha(a.target_config)
        assert prev['weights_sha256']==sha(a.weights/'provenance.json')
        cache=np.load(a.previous/'actual.cache.npy')
        if a.start_pos%2:
            assert prev['pending_valid']
            pending=[np.load(a.previous/('actual.next_'+n+'.npy')) for n in ('kv','score')]
    gold=reference(x,weights['wkv'],weights['wgate'],weights['norm'],a.start_pos,pending)
    model=Model(out,quantize_activation=False);model.input('x',x)
    for role in ('wkv','wgate','norm'):model.input(role,weights[role])
    for name,value in zip(('pending_kv','pending_score'),pending):model.input(name,value,'f32')
    model.input('prior_cache',cache)
    names=['latent','next_kv','next_score','kv','score','pooled']
    types=['bf16','f32','f32','f32','f32','f32']
    for n,d in zip(names,types):model.types[n]=model.ty(gold[n].shape,d)
    operands=['x','wkv','wgate','norm','pending_kv','pending_score']
    model.ops.append(','.join('%'+n for n in names)+' = "ftlpu.kernel.csa_compressor"('+
        ','.join('%'+n for n in operands)+') {start_pos='+str(a.start_pos)+':i64,epsilon=1.000000e-20:f32,'+
        'ftlpu.logical_name="compressor"} : ('+','.join(model.types[n] for n in operands)+') -> ('+
        ','.join(model.types[n] for n in names)+')')
    first=a.start_pos//2
    if groups:
        shape=(groups,1,512);head=model.reshape('latent_head','latent',shape)
        attrs='heads=1:i64,head_dim=512:i64,rotary_dim=64:i64,rotary_offset=448:i64,interleaved=true,'
        attrs+=f'position_offset={2*first}:i64,position_stride=2:i64,theta={float(options["theta"]):.9e}:f32,'
        attrs+=f'yarn_original_length={options["original"]}:i64,yarn_factor={float(options["factor"]):.9e}:f32,'
        attrs+=f'yarn_beta_fast={float(options["beta_fast"]):.9e}:f32,yarn_beta_slow={float(options["beta_slow"]):.9e}:f32'
        rotated=model.op('global_rope','rope',[head],shape,attrs)
        update=model.reshape('global_kv',rotated,(groups,512))
        gold['global_kv']=rotary(gold['latent'],np.arange(first,first+groups)*2,**options)
    else:update='latent'
    model.op('cache','update_rows',['prior_cache',update],(a.capacity,512),f'offset={first}:i64',generic=True)
    gold['cache']=cache.copy()
    if groups:gold['cache'][first:first+groups]=gold['global_kv']
    outputs=[n for n in gold if gold[n].size]
    dtypes={n:'bf16' if n in ('latent','global_kv','cache') else 'f32' for n in outputs}
    limits=dict(projection_relative_l2=1e-5,pool_relative_l2=.003,latent_relative_l2=.01,
        latent_cosine=.9999,global_relative_l2=.01,global_cosine=.9999,local_rope_relative_l2=.001)
    record=None
    try:
        record,actual=execute(a,model,outputs,gold,dtypes,
            f'layer{layer} Compressor + compressed-position RoPE + functional BF16 Global KV cache; no Indexer or attention',
            dict(layer=layer,batch=1,tokens=a.tokens,hidden=a.hidden,width=512,capacity=a.capacity,start_pos=a.start_pos,
                 pending_valid=bool(end%2),valid_cache_rows=end//2,update_rows=groups,update_offset=first,
                 real_full_shape=a.hidden==5120,weights_sha256=sha(a.weights/'provenance.json'),rope=options,limits=limits,
                 previous=str(a.previous.resolve()) if a.previous else None,
                 cache_handoff='Explicit cache input/output via actual C2C; continuation loads preceding device output, not host recomputation; not yet ModelSession internal-state paging',
                 precision='Real BF16 checkpoint Compressor weights; BF16 input; FP32 projection accumulation/pool/pending state; BF16 RNE before RMSNorm, latent, RoPE and Global KV cache; official FP4 QDQ omitted by user approval on 2026-11-17'),
            export_columns=False)
        # The generic trace combines output transfers. Here they include a
        # real cache/state handoff as well as diagnostic intermediates.
        record['timing']['cache_and_diagnostic_readback_cycles']=record['timing'].pop('diagnostic_readback_cycles')
        record['timing']['readback_scope']='Cache, pending state and diagnostic outputs combined; no per-output cycle split in this runner'
        assert all(m['finite'] for m in record['metrics'].values())
        for n in ('kv','score','next_kv','next_score'):
            assert record['metrics'][n]['relative_l2']<limits['projection_relative_l2'],(n,record['metrics'][n])
        preserved=np.ones(a.capacity,dtype=bool);preserved[first:first+groups]=False
        assert same_bits(actual['cache'][preserved],cache[preserved]),'Cache outside update changed'
        record['cache_preservation']=dict(passed=True,untouched_rows=int(preserved.sum()),
            bit_mismatches=int(np.count_nonzero(actual['cache'][preserved].view('<u4')!=cache[preserved].view('<u4'))))
        if groups:
            assert record['metrics']['pooled']['relative_l2']<limits['pool_relative_l2']
            for n in ('latent','global_kv'):
                m=record['metrics'][n]
                assert m['relative_l2']<limits['global_relative_l2'] and m['cosine']>limits['global_cosine'],(n,m)
            local=rotary(actual['latent'],np.arange(first,first+groups)*2,**options)
            record['local_rope']=metric(actual['global_kv'],local)
            assert record['local_rope']['relative_l2']<limits['local_rope_relative_l2']
            assert same_bits(actual['global_kv'][:,:448],actual['latent'][:,:448]),'Non-RoPE prefix changed'
            assert same_bits(actual['cache'][first:first+groups],actual['global_kv']),'Cache update differs from producer'
            # Independent unsplit reference covers the full live cache history.
            entire=reference(all_x,weights['wkv'],weights['wgate'],weights['norm'])
            history=rotary(entire['latent'],np.arange(end//2)*2,**options)
            np.save(out/'cache.live.unsplit_reference.npy',history)
            record['cache_vs_unsplit_reference']=metric(actual['cache'][:end//2],history)
            m=record['cache_vs_unsplit_reference']
            assert m['relative_l2']<limits['global_relative_l2'] and m['cosine']>limits['global_cosine'],m
            fp4=official_global_fp4_qdq(actual['global_kv'])
            np.save(out/'global_kv.fp4_reference.npy',fp4)
            record['fp4_comparison']=dict(scope='Isolate official group16 E2M1/E4M3-scale QDQ on identical device post-RoPE Global KV; not whole-model accuracy',
                metric=metric(actual['global_kv'],fp4),changed_elements=int(np.count_nonzero(actual['global_kv']!=fp4)),elements=int(fp4.size))
        if record['pending_valid']:
            assert same_bits(actual['next_kv'],actual['kv'][-1:]) and same_bits(actual['next_score'],actual['score'][-1:])
        record['status']='passed'
    except Exception as error:
        if record is not None:record.update(status='failed',error=str(error))
        raise
    finally:
        if record is not None:
            (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
            print(json.dumps({k:record[k] for k in ('status','metrics','local_rope','cache_preservation','cache_vs_unsplit_reference','fp4_comparison','timing','error') if k in record},indent=2),flush=True)


if __name__=='__main__':main()
