"""Build a position-correct long-context fixture from a periodic L20 post-RMSNorm input.

This is test input preparation. All projections, normalizations and absolute-position
rotations consumed by the attention test come from executed device programs.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from deepseek_v41_decoder_batch_attention import rotary_options
from deepseek_v41_indexer_test import execute, rotary
from deepseek_v41_mhc_test import metric
from deepseek_v41_qkv_reference import norm, project_bf16_activation, tensor
from deepseek_v41_swa_test import Model
from import_deepseek_v41_layer0_qkv import REVISION, pinned_config
from import_hf_decoder_layer import bf16, read_bf16


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accepted(args, model, gold):
    limits = {'relative_l2': .01, 'cosine': .9999}
    summary = model.folder/'summary.json'
    # Fingerprint the logical graph and its actual operands before reusing a
    # completed stage during a retry of a later range of positions.
    identity = hashlib.sha256()
    for op in model.ops:
        identity.update(op.encode())
    for file in model.files:
        identity.update(bytes.fromhex(sha(Path(file))))
    identity.update(bytes.fromhex(sha(args.target_config)))
    for exe in ('compiler/ftlpu-compile.exe','runtime/compiled_stage_file_runner.exe','runtime/ftlpu_icu_program_export.exe'):
        program = args.build_dir/exe
        if not program.exists():
            program = program.with_suffix('')
        identity.update(bytes.fromhex(sha(program)))
    if args.resume and summary.is_file():
        previous = json.loads(summary.read_bytes())
        if previous.get('status') == 'passed' and previous.get('producer_identity') == identity.hexdigest():
            files = {key:model.folder/('actual.'+key+'.npy') for key in gold}
            if all(f.is_file() and sha(f)==previous['actual_sha256'][n] for n,f in files.items()):
                return {name:np.load(file,allow_pickle=False) for name,file in files.items()}
    rec, actual = execute(args, model, list(gold), gold, {n:'bf16' for n in gold},
                          'L20 long-cache fixture producer', {'limits':limits,'producer_identity':identity.hexdigest()},
                          export_columns=False)
    ok = all(v['finite'] and v['relative_l2'] < limits['relative_l2'] and v['cosine'] > limits['cosine']
             for v in rec['metrics'].values())
    rec['status'] = 'passed' if ok else 'failed'
    rec['actual_sha256'] = {name:sha(model.folder/('actual.'+name+'.npy')) for name in actual}
    summary.write_text(json.dumps(rec, indent=2)+'\n')
    if not ok:
        raise ValueError(rec['metrics'])
    return actual


def make_model(path):
    path.mkdir(parents=True, exist_ok=True)
    return Model(path, quantize_activation=False)


def weight(model, folder, name, dtype, shape):
    meta = json.loads((folder/'provenance.json').read_bytes())
    assert meta['revision'] == REVISION and meta['layer'] == 20
    value = tensor(folder, meta, name, dtype, shape)
    model.input(name, value, {'BF16':'bf16','F8_E4M3':'f8E4M3FN','F8_E8M0':'f8E8M0FNU'}[dtype])
    return value


def unrotated_keys(a, out, x, latent):
    m = make_model(out/'unrotated_keys')
    t = len(x)
    m.input('x', x)
    m.input('latent', latent)
    wk = weight(m, a.index_weights, 'wk', 'BF16', (128,512))
    ki = weight(m, a.index_weights, 'k_norm', 'BF16', (128,))
    kw = weight(m, a.window_weights, 'kv_norm', 'BF16', (512,))
    wkv = weight(m, a.window_weights, 'wkv', 'F8_E4M3', (512,5120))
    scale = weight(m, a.window_weights, 'wkv_scale', 'F8_E8M0', (16,160))
    wt = m.op('wk_t','transpose',['wk'],(512,128),'permutation=array<i64:1,0>',generic=True)
    raw = m.op('index_raw','matmul',['latent',wt],(t,128),
               f'm={t}:i64,n=128:i64,k=512:i64,unit="MXM",rhs_scale=1.0:f32,mxm_precision="bf16"',generic=True)
    wp = m.projection('window_raw','x','wkv','wkv_scale',t,512)
    for name, value, gamma, width in [('index',raw,'k_norm',128),('window',wp,'kv_norm',512)]:
        m.op(name,'rms_norm',[value,gamma],(t,width),'axis=1:i64,epsilon=1.0e-20:f32')
    gold = {'index':norm(bf16(latent @ wk.T),ki,1e-20),
            'window':norm(project_bf16_activation(x,wkv,scale),kw,1e-20)}
    return accepted(a,m,gold)


def rotate_batch(a, folder, stages, opt):
    m = make_model(folder)
    gold = {}
    for name, (value, first) in stages.items():
        tokens, heads, width = value.shape
        src = m.input(name+'_input', value)
        attrs = (f'heads={heads}:i64,head_dim={width}:i64,rotary_dim=64:i64,rotary_offset={width-64}:i64,'
                 f'interleaved=true,position_offset={first}:i64,theta={opt["theta"]:.9e}:f32,'
                 f'yarn_original_length={opt["original"]}:i64,yarn_factor={opt["factor"]:.9e}:f32,'
                 f'yarn_beta_fast={opt["beta_fast"]:.9e}:f32,yarn_beta_slow={opt["beta_slow"]:.9e}:f32')
        m.op(name,'rope',[src],value.shape,attrs)
        gold[name] = rotary(value,np.arange(first,first+tokens),**opt)
    return accepted(a,m,gold)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('build-dir','target-config','source','window-weights','index-weights','output-dir'):
        p.add_argument('--'+arg,required=True,type=Path)
    p.add_argument('--position',type=int,default=512)
    p.add_argument('--chunk-size',type=int,default=128)
    p.add_argument('--resume',action='store_true',help='Reuse stages with the same graph, operands, tools, and checked output bytes')
    a=p.parse_args()
    out=a.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(pinned_config())['text_config']
    size=cfg['sliding_window']
    src=a.source.resolve()
    record=dict(status='preparing',revision=REVISION,layer=20,position=a.position,raw_macro=True,
                source=str(src),period=32,window_layout='physical ring, slot = absolute position modulo window',
                scope='Periodic repetition of one accepted 32-row post-RMSNorm input. Fixed checkpoint weights. Absolute-position YaRN runs on device; fixture preparation excluded from decode timing.',
                command=sys.argv)
    try:
        assert a.position>=size and a.position%32==0 and a.chunk_size>0 and a.chunk_size%32==0
        readme={}
        for stage in ('qkv','global','indexer'):
            s=json.loads((src/stage/'summary.json').read_bytes())
            assert s['status']=='passed' and s['revision']==REVISION and s['signatures']['target']==sha(a.target_config)
            assert s['layer']==20 and s['position']==0 and s['tokens']==32
            readme[stage]=sha(src/stage/'summary.json')
        for role in ('global','qkv','indexer'):
            assert sha(src/role/'x.bin')==sha(src/'global/x.bin')
        def device(stage,name):
            file=src/stage/('actual.'+name+'.npy')
            readme[stage+'/'+name]=sha(file)
            return np.load(file,allow_pickle=False)
        x=read_bf16(src/'global/x.bin',(32,5120))
        latent=device('global','latent')
        base=unrotated_keys(a,out,x,latent)
        query=device('qkv','q').reshape(32,64,512)[:1]
        iq=device('indexer','q').reshape(32,32,128)[:1]
        iw=device('indexer','w').reshape(32,32)[:1]
        opt=rotary_options(cfg)
        result={'global_kv':[], 'index_k':[], 'window_kv':[]}
        # Input rows repeat by construction. Reuse the invariant projections;
        # every distinct YaRN position still has to run on the device.
        for first in range(0,a.position+1,a.chunk_size):
            n=min(a.chunk_size,a.position+1-first)
            ids=np.arange(first,first+n)%32
            stages={'global_kv':(latent[ids,None,:],first),'index_k':(base['index'][ids,None,:],first)}
            left=max(first,a.position-size+1)
            if left<first+n:
                stages['window_kv']=(base['window'][np.arange(left,first+n)%32,None,:],left)
            if first+n==a.position+1:
                # The chosen hidden input matches token zero. Its device Q at
                # position zero is exactly the unrotated Q (cos=1, sin=0).
                stages.update(main_q=(query,a.position),index_q=(iq,a.position))
            outputs=rotate_batch(a,out/f'positions_{first}_{first+n-1}',stages,opt)
            for name,arr in outputs.items():
                if name in result:result[name].append(arr[:,0,:])
                else:np.save(out/(name+'.npy'),arr)
        for name,parts in result.items():
            values=np.concatenate(parts)
            if name=='window_kv':
                keys=(np.arange(size)+a.position-size+1)%size
                ring=np.empty_like(values);ring[keys]=values;values=ring
            np.save(out/(name+'.npy'),values)
        np.save(out/'index_w.npy',iw)
        # Check provenance of the unrotated reconstructions against the
        # independently accepted cold prompt before declaring the fixture ready.
        for name,original,expected in [('index',base['index'],device('indexer','k')),('window',base['window'],device('qkv','window_kv'))]:
            comparison=metric(rotary(original,np.arange(32),**opt),expected.reshape(original.shape))
            assert comparison['relative_l2']<.01 and comparison['cosine']>.9999,comparison
            record[name+'_cold_comparison']=comparison
        record.update(status='passed',source_sha256=readme,hashes={p.stem:sha(p) for p in out.glob('*.npy')})
    except Exception as exc:
        record.update(status='failed',error=repr(exc))
        raise
    finally:
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    main()
