"""Short-context B32 CSA producers, consumer and independent acceptance."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from deepseek_v41_global_kv_test import official_global_fp4_qdq
from deepseek_v41_indexer_test import execute, fp4_qdq, rotary, score_reference, topk_op
from deepseek_v41_layer2_pre_moe_test import inverse_rotary
from deepseek_v41_mhc_test import metric, collapse, expand, reference as mixes
from deepseek_v41_qkv_reference import norm, project_bf16_activation, project_grouped_bf16_activation
from deepseek_v41_swa_core_test import reference as attention_reference
from deepseek_v41_swa_test import Model
from import_hf_decoder_layer import bf16,read_bf16


def report(folder):
    record=json.loads((folder/'summary.json').read_text())
    assert record['status']=='passed',folder
    return record


def array(folder,name):
    report(folder)
    return np.load(folder/f'actual.{name}.npy',allow_pickle=False)


def weight(folder,name,model=None):
    tensors=json.loads((folder/'provenance.json').read_text())['tensors']
    role=name if name in tensors else 'attn_'+name
    entry=tensors[role]
    path=folder/entry.get('file',role+'.bin')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
    dtype=entry['dtype']
    value=(read_bf16(path,entry['shape']) if dtype=='BF16' else
           np.fromfile(path,'<f4' if dtype=='F32' else 'u1').reshape(entry['shape']))
    if model is not None:
        model.input(name,value,{'BF16':'bf16','F32':'f32','F8_E4M3':'f8E4M3FN','F8_E8M0':'f8E8M0FNU'}[dtype])
    return value


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rotary_options(cfg):
    yarn=cfg['rope_scaling']
    return dict(theta=cfg['compress_rope_theta'],original=yarn['original_max_position_embeddings'],
                factor=yarn['factor'],beta_fast=yarn['beta_fast'],beta_slow=yarn['beta_slow'])


def rotate(m,name,source,data,width,position,opt):
    shape=data.shape; heads=shape[1]
    operand=m.reshape(name+'_heads',source,shape)
    m.op(name,'rope',[operand],shape,
         f'heads={heads}:i64,head_dim={width}:i64,rotary_dim=64:i64,rotary_offset={width-64}:i64,'
         f'interleaved=true,position_offset={position}:i64,position_stride=0:i64,theta={opt["theta"]:.9e}:f32,'
         f'yarn_original_length={opt["original"]}:i64,yarn_factor={opt["factor"]:.9e}:f32,'
         f'yarn_beta_fast={opt["beta_fast"]:.9e}:f32,yarn_beta_slow={opt["beta_slow"]:.9e}:f32')
    return rotary(data,np.full(32,position),**opt)


def bf16_linear(m,name,source,data,weights):
    role,w=weights
    n,k=w.shape
    wt=m.op(name+'_wt','transpose',[role],(k,n),'permutation=array<i64:1,0>',generic=True)
    m.op(name,'matmul',[source,wt],(32,n),f'm=32:i64,n={n}:i64,k={k}:i64,unit="MXM",rhs_scale=1.0:f32,mxm_precision="bf16"',generic=True)
    return bf16(data@w.T)


def seed_folder(a,owner):
    if owner==14:
        return a.results.resolve()/'deepseek_v41_flash_layer14_attn_prefill/connected'
    name='layer2_pre_moe_prefill' if owner==2 else f'layer{owner}_attention'
    return a.results.resolve()/f'deepseek_v41_flash_{name}/connected'


def producer_weights(a,layer,role):
    if layer==14:
        field='compressor' if role=='global_kv' else role
        return a.results.resolve()/'deepseek_v41_flash_layer14_attn_prefill'/f'{field}_weights'
    if layer==2:
        sub='compressor' if role=='global_kv' else role
        return a.results.resolve()/f'deepseek_v41_flash_layer2_{sub}_prefill/weights'
    return a.results.resolve()/f'deepseek_v41_flash_layer{layer}_{role}/weights'


def previous(a,stage,name,prefill_name,width,owner):
    results=a.results.resolve()
    if a.step==1:
        folder=seed_folder(a,owner)/stage
        prior=array(folder,prefill_name).reshape(-1,width)
        return np.repeat(prior[:,None,:],32,axis=1)
    folder=step_dir(a,owner).parent/f'step{a.step-1}'/stage
    return array(folder,name).reshape(-1,32,width)


def global_dependencies(a,root):
    previous_cache=(seed_folder(a,a.layer)/'global/actual.global_kv.npy' if a.step==1 else
                    root.parent/f'step{a.step-1}/global/actual.cache.npy')
    paths=[root/'norm/actual.normalized.npy',previous_cache,
           producer_weights(a,a.layer,'global_kv')/'provenance.json',a.target_config]
    if (31+a.step)%2 and a.layer in (2,14):
        paths.extend(root.parent/f'step{a.step-1}/global'/f'actual.next_{n}.npy' for n in ('kv','score'))
    return {str(p):digest(p) for p in paths}


def append_state(m,name,prior,source,current):
    pos,b,w=prior.shape
    old=np.zeros((pos+1,b,w),'f4');old[:pos]=prior
    base=m.input(name+'_prior',old.reshape(-1,w))
    row=m.reshape(name+'_current',source,(b,w))
    m.op(name,'update_rows',[base,row],((pos+1)*b,w),f'offset={pos*b}:i64',generic=True)
    old[pos]=current.reshape(b,w)
    return old.reshape(-1,w)


def check(value,gold,limit=.01,cos=.9999):
    err=metric(value,gold)
    assert err['finite'] and err['relative_l2']<limit and err['cosine']>cos,err
    return err


def run_stage(a,m,gold,types,role,pos,extra=None,column_outputs=()):
    summary,actual=execute(a,m,list(gold),gold,{n:types.get(n,'bf16') for n in gold},
                           role,dict(batch=32,sequence=1,tokens=32,position=pos,layer=a.layer,**(extra or {})),
                           export_columns=False,column_outputs=column_outputs)
    return summary,actual


def passed(folder,summary):
    summary['status']='passed'
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))


def paired_global_stage(a,root,pos,opt):
    from deepseek_v41_compressor_test import reference
    folder=root/'global';folder.mkdir(exist_ok=True);m=Model(folder,False)
    weights=producer_weights(a,a.layer,'global_kv')
    x=array(root/'norm','normalized');m.input('x',x)
    wk,wg,gamma=[weight(weights,n,m) for n in ('wkv','wgate','norm')]
    batch,width=len(x),len(gamma)
    emit=bool(pos%2)
    state=[]
    for n in ('kv','score'):
        value=(array(root.parent/f'step{a.step-1}/global','next_'+n) if emit else
               np.zeros((batch,width),'f4'))
        assert value.shape==(batch,width)
        m.input('pending_'+n,value,'f32');state.append(value)
    refs=[reference(x[i:i+1],wk,wg,gamma,pos,[v[i:i+1] for v in state]) for i in range(batch)]
    names=['latent','next_kv','next_score','kv','score','pooled']
    gold={n:np.concatenate([r[n] for r in refs]) for n in names}
    types={n:'f32' for n in names if n!='latent'}
    for n in names:m.types[n]=m.ty(gold[n].shape,types.get(n,'bf16'))
    args=['x','wkv','wgate','norm','pending_kv','pending_score']
    m.ops.append(','.join('%'+n for n in names)+' = "ftlpu.kernel.csa_compressor"('+
                 ','.join('%'+n for n in args)+f') {{start_pos={pos}:i64,epsilon=1.0e-20:f32,'+
                 'ftlpu.logical_name="compressor"} : ('+','.join(m.types[n] for n in args)+
                 ') -> ('+','.join(m.types[n] for n in names)+')')
    old=previous(a,'global','cache','global_kv',width,a.layer)
    assert old.shape==(pos//2,batch,width)
    if emit:
        current=rotate(m,'global_kv','latent',gold['latent'][:,None,:],width,pos-1,opt)
        gold['global_kv']=current
        gold['cache']=append_state(m,'cache',old,'global_kv',current)
    else:
        flat=old.reshape(-1,width);m.input('prior_cache',flat)
        m.op('cache','update_rows',['prior_cache','latent'],flat.shape,f'offset={len(flat)}:i64',generic=True)
        gold['cache']=flat
    gold={n:v for n,v in gold.items() if v.size}
    s,actual=run_stage(a,m,gold,types,'Ratio-two B32 Compressor and Global KV',pos,
                        dict(pending_valid=not emit,valid_cache_rows=(pos+1)//2,append_rows=int(emit)))
    for n in gold:
        limit=1e-5 if n in ('kv','score','next_kv','next_score') else .003 if n=='pooled' else .01
        for value,expected in zip(actual[n],gold[n]):check(value,expected,limit)
    for n in ('kv','score'):
        np.testing.assert_array_equal(actual['next_'+n].view('u4'),actual[n].view('u4'))
    hist=old.reshape(-1,width)
    np.testing.assert_array_equal(actual['cache'][:len(hist)].view('u4'),hist.view('u4'))
    if emit:
        np.testing.assert_array_equal(actual['cache'][len(hist):].view('u4'),
                                      actual['global_kv'].reshape(batch,width).view('u4'))
    s.update(history_and_current_bits_exact=True,dependencies=global_dependencies(a,root))
    passed(folder,s)


def global_stage(a,root,pos,opt):
    folder=root/'global';folder.mkdir(exist_ok=True);m=Model(folder,False)
    weights=a.results.resolve()/f'deepseek_v41_flash_layer{a.layer}_global_kv/weights'
    x=array(root/'norm','normalized');m.input('x',x)
    proj=bf16_linear(m,'projected','x',x,('wkv',weight(weights,'wkv',m)))
    g=weight(weights,'norm',m); z=norm(proj,g,1e-20)
    m.op('latent','rms_norm',['projected','norm'],z.shape,'axis=1:i64,epsilon=1.0e-20:f32')
    current=rotate(m,'global_kv','latent',z[:,None,:],512,pos,opt)
    old=previous(a,'global','cache','global_kv',512,a.layer)
    cache=append_state(m,'cache',old,'global_kv',current)
    gold=dict(latent=z,global_kv=current,cache=cache)
    s,actual=run_stage(a,m,gold,{},'B32 global KV owner and per-request cache append',pos)
    for n in gold:check(actual[n],gold[n])
    np.testing.assert_array_equal(actual['cache'][:-32].view('u4'),old.reshape(-1,512).view('u4'))
    np.testing.assert_array_equal(actual['cache'][-32:].view('u4'),actual['global_kv'].reshape(32,512).view('u4'))
    s['official_fp4_cache']=metric(actual['cache'],official_global_fp4_qdq(actual['cache']))
    s['history_and_current_bits_exact']=True
    s['dependencies']=global_dependencies(a,root)
    passed(folder,s)


def select(m,name,source,indices,shape):
    return m.op(name,'indexed_view',[source],shape,'sources=array<i64:'+','.join(['0']*len(indices))+
                '>,indices=array<i64:'+','.join(map(str,indices))+'>',generic=True)


def index_dependencies(a,root,owner_root,owner):
    weight_manifest=producer_weights(a,a.layer,'indexer')/'provenance.json'
    inputs=[root/'norm/actual.normalized.npy',weight_manifest,a.target_config]
    if a.layer==owner:
        inputs.append(root/'global/summary.json')
        if (root/'global/actual.latent.npy').exists():inputs.append(root/'global/actual.latent.npy')
        inputs.append(seed_folder(a,owner)/'indexer/actual.k.npy'
                      if a.step==1 else root.parent/f'step{a.step-1}/indexer/actual.k.npy')
    else:
        inputs.append(owner_root/'indexer/actual.k.npy')
        inputs.extend(owner_root/f'indexer/actual.mask{b}.npy' for b in range(32))
    return {str(p):digest(p) for p in inputs}


def index_stage(a,root,owner_root,owner,pos,cfg,opt):
    folder=root/'indexer';folder.mkdir(exist_ok=True);m=Model(folder,False)
    weights=producer_weights(a,a.layer,'indexer')
    x=array(root/'norm','normalized');m.input('x',x)
    def project(name,source,data,role):
        w=weight(weights,role,m);s=weight(weights,role+'_scale',m)
        m.projection(name,source,role,role+'_scale',32,len(w))
        return project_bf16_activation(data,w,s)
    qa=project('qa','x',x,'wq_a');g=weight(weights,'q_norm',m)
    m.op('qr','rms_norm',['qa','q_norm'],qa.shape,'axis=1:i64,epsilon=1.0e-20:f32')
    qb=project('qb','qr',norm(qa,g,1e-20),'wq_b')
    q=rotate(m,'q','qb',qb.reshape(32,32,128),128,pos,opt)
    w=bf16_linear(m,'w','x',x,('weights_proj',weight(weights,'weights_proj',m)))
    gold=dict(q=q,w=w)
    ratio=cfg['compress_ratios'][owner]
    emit=(pos+1)%ratio==0
    if a.layer==owner:
        prior=previous(a,'indexer','k','k',128,owner)
    if a.layer==owner and emit:
        latent=array(root/'global','latent');m.input('latent',latent)
        kraw=bf16_linear(m,'kraw','latent',latent,('wk',weight(weights,'wk',m)))
        kg=weight(weights,'k_norm',m);kn=norm(kraw,kg,1e-20)
        m.op('kn','rms_norm',['kraw','k_norm'],kn.shape,'axis=1:i64,epsilon=1.0e-20:f32')
        knew=rotate(m,'k_new','kn',kn[:,None,:],128,pos+1-ratio,opt)
        cache=append_state(m,'k',prior,'k_new',knew);gold.update(k_new=knew,k=cache)
    elif a.layer==owner:
        cache=prior.reshape(-1,128);m.input('k',cache);gold['k']=cache
    else:
        cache=array(owner_root/'indexer','k');m.input('k',cache)
    length=(pos+1)//ratio
    k=cache.reshape(length,32,128)
    # The fixture forks a single device-produced prefill prefix. Its immutable
    # keys are shared; every appended position owns a distinct key per request.
    prompt=(pos+1-a.step)//ratio
    assert prompt>0
    np.testing.assert_array_equal(k[:prompt],np.broadcast_to(k[:prompt,:1],k[:prompt].shape))
    prefix_key=select(m,'prefix_key','k',[(t*32)*128+d for t in range(prompt) for d in range(128)],(prompt,128))
    branches=[m.op('prefix_scores','indexer_scores',['q',prefix_key,'w'],(32,prompt),generic=True)]
    gold['prefix_scores']=score_reference(q,k[:prompt,0],w)
    for t in range(prompt,length):
        key=select(m,f'new_keys_{t}','k',range(t*4096,(t+1)*4096),(32,128))
        branches.append(m.op(f'new_scores_{t}','indexer_scores',['q',key,'w'],(32,32),generic=True))
        gold[branches[-1]]=score_reference(q,k[t],w)
    publishes=a.layer==cfg['candidate_source_layer_id']
    candidate_branches=[]
    if publishes:
        for i,branch in enumerate(branches):
            candidate_branches.append(m.op(f'candidate_branch_{i}','vector_alu',[branch,branch],
                (32,prompt if i==0 else 32),
                'kind="multiply",use_immediate=true,immediate=1.0:f32,reduce=false,ftlpu.vector_require_fp32',dtype='f32'))
    for b in range(32):
        sources=[0]*prompt+list(range(1,len(branches)))
        indices=list(range(b*prompt,(b+1)*prompt))+[b*32+b]*(length-prompt)
        addresses='sources=array<i64:'+','.join(map(str,sources))+'>,indices=array<i64:'+','.join(map(str,indices))+'>'
        scores=m.op(f'scores{b}','indexed_view',branches,(1,length),addresses,generic=True)
        topk_op(m,f'indices{b}',scores,1,length,cfg['index_topk'],pos,ratio,cfg['sliding_window'])
        gold[f'indices{b}']=(cfg['sliding_window']+np.arange(length,dtype='f4'))[None,:]
        if publishes:
            width=cfg['candidate_block_size'];blocks=(length+width-1)//width
            fp=m.op(f'candidate_scores{b}','indexed_view',candidate_branches,(1,length),addresses,dtype='f32',generic=True)
            m.op(f'mask{b}','candidate_block_mask',[fp],(1,blocks),
                 f'block_size={width}:i64,keep_blocks={cfg["candidate_topk_blocks"]}:i64,query_position={pos}:i64',
                 dtype='f32',generic=True)
            gold[f'mask{b}']=np.ones((1,blocks),'f4')
    types={n:'f32' for n in gold if n.startswith(('indices','mask'))}
    # The diagnostic score dump can read one word of 32 requests per key.
    # TopK still consumes the original request-major logical score tensor.
    s,actual=run_stage(a,m,gold,types,'B32 request-local Indexer and chronological selected rows',pos,
                       column_outputs=('prefix_scores',) if prompt%32 else ())
    for n in gold:
        if n in types:np.testing.assert_array_equal(actual[n],gold[n])
        elif n in branches:check(actual[n],gold[n],.02,.9998)
        else:check(actual[n],gold[n])
    if a.layer==owner:
        hist=prior.reshape(-1,128)
        np.testing.assert_array_equal(actual['k'][:len(hist)].view('u4'),hist.view('u4'))
        if emit:np.testing.assert_array_equal(actual['k'][len(hist):].view('u4'),actual['k_new'].reshape(32,128).view('u4'))
        s['history_and_current_bits_exact']=True
    else:
        masks=[array(owner_root/'indexer',f'mask{b}') for b in range(32)]
        for b,mask in enumerate(masks):
            selected=actual[f'indices{b}'].astype(np.int64)-cfg['sliding_window']
            assert (mask[0,selected//cfg['candidate_block_size']]==1).all()
        s['owner_mask_all_selected_rows_visible']=True
    s['normalized_input_sha256']=digest(root/'norm/actual.normalized.npy')
    s['dependencies']=index_dependencies(a,root,owner_root,owner)
    device_keys = actual.get('k',cache).reshape(length,32,128)
    scores=np.column_stack([actual['prefix_scores'],*(np.diag(actual[branch]) for branch in branches[1:])])
    local = np.concatenate([score_reference(actual['q'][b:b+1],device_keys[:,b],actual['w'][b:b+1]) for b in range(32)])
    s['local_scores']=check(scores,local,.005,.9999)
    q4,k4 = fp4_qdq(actual['q']),fp4_qdq(device_keys)
    fp4 = np.concatenate([score_reference(q4[b:b+1],k4[:,b],actual['w'][b:b+1]) for b in range(32)])
    s['fp4_comparison']=dict(scores=metric(scores,fp4),visible_ranking_changed_requests=int(np.any(
        np.argsort(-scores,axis=1,kind='stable')!=np.argsort(-fp4,axis=1,kind='stable'),axis=1).sum()),
        selected_set_changed_requests=0,all_visible_fit=length<=cfg['index_topk'])
    passed(folder,s)


def step_dir(a,layer):
    base = getattr(a, 'run_root', None) or a.results
    return base.resolve()/f'deepseek_v41_flash_layer{layer}_pre_moe_decode_b32'/f'step{a.step}'


def previous_window(a,package):
    if a.step==1:
        prior=array(package/'connected/qkv','window_kv')
        assert prior.shape==(32,512)
        return np.repeat(prior[:,None,:],32,axis=1)
    return array(step_dir(a,a.layer).parent/f'step{a.step-1}/core','window_cache').reshape(-1,32,512)


def check_previous_state(a,root,position,owner,ratio):
    """Check the prior device bytes against the next invocation's logical BF16 input."""
    if a.step==1:
        return {}
    previous_root=root.parent/f'step{a.step-1}'
    prior=report(previous_root)
    assert (prior['layer'],prior['batch'],prior['next_position'])==(a.layer,32,position)
    tensors=[('core','window_cache','window_cache_prior',512,1)]
    if a.layer==owner:
        append=(position+1)%ratio==0
        for stage,name,width in [('global','cache',512),('indexer','k',128)]:
            binding=name+'_prior' if append else ('prior_cache' if name=='cache' else name)
            tensors.append((stage,name,binding,width,ratio))
    result={}
    for stage,name,binding,width,compression in tensors:
        names=report(previous_root/stage)['outputs']
        path=previous_root/stage/f'actual.{list(names).index(name)}.bin'
        data=path.read_bytes()
        assert len(data)==(position//compression)*32*width*2
        bound=root/stage/(binding+'.bin')
        encoded=bound.read_bytes()
        assert len(encoded)==((position+1)//compression)*32*width*2
        assert encoded[:len(data)]==data,(stage,name,'previous state input')
        result[name]=dict(source=str(path),input=str(bound),bytes=len(data),sha256=digest(path))
    if a.layer==owner and ratio==2 and (position+1)%ratio==0:
        outputs=list(report(previous_root/'global')['outputs'])
        for name in ('kv','score'):
            path=previous_root/'global'/f"actual.{outputs.index('next_'+name)}.bin"
            bound=root/'global'/f'pending_{name}.bin'
            data=path.read_bytes()
            assert len(data)==32*512*4 and bound.read_bytes()==data,('pending',name)
            result['pending_'+name]=dict(source=str(path),input=str(bound),bytes=len(data),sha256=digest(path))
    return result


def run_attention(a,root,package,pos,cfg):
    owner=max(i for i in cfg['kv_source_layer_ids'] if i<=a.layer)
    index=max(i for i in cfg['index_source_layer_ids'] if i<=a.layer)
    length=pos+1; opt=rotary_options(cfg)
    ratio=cfg['compress_ratios'][owner]
    global_length=length//ratio
    assert ratio in (1,2) and length<=cfg['sliding_window'] and 0<global_length<=cfg['index_topk']
    owner_root=step_dir(a,owner)
    if a.layer==owner and a.from_stage not in ('indexer','core'):
        path=root/'global/summary.json'
        prior=json.loads(path.read_text()) if path.is_file() else {}
        if a.from_stage=='global' or prior.get('status')!='passed' or prior.get('dependencies')!=global_dependencies(a,root):
            if ratio==2:paired_global_stage(a,root,pos,opt)
            else:global_stage(a,root,pos,opt)
    if a.layer==index and a.from_stage!='core':
        path=root/'indexer/summary.json'
        prior=json.loads(path.read_text()) if path.is_file() else {}
        if a.from_stage=='indexer' or prior.get('status')!='passed' or prior.get('dependencies')!=index_dependencies(a,root,owner_root,owner):
            index_stage(a,root,owner_root,owner,pos,cfg,opt)
    global_kv=array(owner_root/'global','cache').reshape(global_length,32,512)
    q=array(root/'qkv','q').reshape(32,64,512)
    current=array(root/'qkv','window_kv')
    folder=root/'core';folder.mkdir(exist_ok=True);m=Model(folder,False)
    prior=previous_window(a,package)
    assert prior.shape==(pos,32,512)
    m.input('new_window',current);m.input('query',q.reshape(32,1,64,512))
    global_source=m.input('global',global_kv.reshape(-1,512))
    local=append_state(m,'window_cache',prior,'new_window',current).reshape(length,32,512)
    # Both visible ranges are exhaustive on this prefix. Compose the two
    # operands as a logical tensor; the compiler owns all physical addresses.
    visible=length+global_length
    zero=m.input('empty',np.zeros((visible*32,512),'f4'))
    partial=m.op('window_part','update_rows',[zero,'window_cache'],(visible*32,512),'offset=0:i64',generic=True)
    both=m.op('both','update_rows',[partial,global_source],(visible*32,512),f'offset={length*32}:i64',generic=True)
    times=m.reshape('time_major',both,(visible,32,512))
    batches=m.op('by_request','transpose',[times],(32,visible,512),'permutation=array<i64:1,0,2>',generic=True)
    kv=m.reshape('kv',batches,(32,visible,1,512))
    sinks=weight(a.qkv_weights,'attn_sink')
    ctx=m.op('attention','dense_attention',['query',kv,kv],(32,1,64,512),
             f'scale={512**-.5:.9e}:f32,causal=false,query_position=0:i64,attention_sinks=array<f32:'+
             ','.join(f'{v:.9e}' for v in sinks)+'>')
    m.reshape('context',ctx,(32,64,512))
    def reference(g):
        return np.stack([attention_reference(q[b:b+1],np.concatenate((local[:,b],g[:,b])),
                                             sinks,causal=False)[0] for b in range(32)])
    gold=dict(context=bf16(reference(global_kv).astype('f4')),window_cache=local.reshape(-1,512))
    s,actual=run_stage(a,m,gold,{},'B32 short-context window and shared global KV attention',pos,
                       dict(global_kv_owner=owner,index_owner=index,selected_rows_per_request=visible))
    np.testing.assert_array_equal(actual['window_cache'].view('u4'),gold['window_cache'].view('u4'))
    s['per_request_context']=[check(v,g) for v,g in zip(actual['context'],gold['context'])]
    s['global_fp4_difference']=metric(reference(global_kv),reference(official_global_fp4_qdq(global_kv)))
    s['window_history_and_current_bits_exact']=True
    s['selection_mode']='static chronological ranges when all visible positions fit; device TopK verified at chain acceptance'
    s['producer_sha256']={str(p):digest(p) for p in
        [root/'qkv/actual.q.npy',root/'qkv/actual.window_kv.npy',owner_root/'global/actual.cache.npy']}
    passed(folder,s)


def reference_residual(root,with_engram):
    x=read_bf16(root/'entry/x.bin',(32,4,5120))
    if not with_engram:
        return x
    folder=root/'engram'
    report(folder)
    actual=read_bf16(folder/'actual.0.bin',(4*5120,32)).T.reshape(x.shape)
    np.testing.assert_array_equal(x.view('u4'),actual.view('u4'))
    return np.load(folder/'expected.npy',allow_pickle=False)


def accept_batch(a,root,package,pos,config):
    cfg=json.loads(config.read_text())['text_config']
    owner=max(i for i in cfg['kv_source_layer_ids'] if i<=a.layer)
    index=max(i for i in cfg['index_source_layer_ids'] if i<=a.layer)
    opt=rotary_options(cfg);positions=np.full(32,pos)
    with_engram=a.layer in cfg['engram_layer_ids']
    entry=root/'entry';x=reference_residual(root,with_engram)
    incoming=read_bf16(entry/'incoming_pre.bin',(32,4))
    out=a.output_weights;w=a.qkv_weights
    pre,post,comb,_=mixes(x,*(weight(out,'hc_attn_'+n) for n in ('fn','scale','base')))
    normalized=norm(collapse(x,incoming),weight(out,'attn_norm'),1e-20)
    def linear(value,role):
        return project_bf16_activation(value,weight(w,role),weight(w,role+'_scale'))
    qr=norm(linear(normalized,'wq_a'),weight(w,'q_norm'),1e-20)
    q=rotary(linear(qr,'wq_b').reshape(32,64,512),positions,**opt)
    kv=rotary(norm(linear(normalized,'wkv'),weight(w,'kv_norm'),1e-20),positions,**opt)
    local=np.concatenate((previous_window(a,package),kv[None]))
    global_folder=step_dir(a,owner)/'global'
    ratio=cfg['compress_ratios'][owner];length=(pos+1)//ratio
    global_kv=np.load(global_folder/'cache.expected.npy').reshape(length,32,512).copy()
    if owner==a.layer and (pos+1)%ratio==0:
        cg=producer_weights(a,owner,'global_kv')
        if ratio==2:
            from deepseek_v41_compressor_test import reference
            last=step_dir(a,owner).parent/f'step{a.step-1}/entry'
            report(last)
            prior_x=reference_residual(last.parent,with_engram)
            prior_mix=read_bf16(last/'incoming_pre.bin',(32,4))
            prior_norm=norm(collapse(prior_x,prior_mix),weight(out,'attn_norm'),1e-20)
            wk,wg,gamma=[weight(cg,n) for n in ('wkv','wgate','norm')]
            latent=np.concatenate([reference(np.stack((old,new)),wk,wg,gamma)['latent']
                                   for old,new in zip(prior_norm,normalized)])
        else:
            latent=norm(bf16(normalized@weight(cg,'wkv').T),weight(cg,'norm'),1e-20)
        global_kv[-1]=rotary(latent,positions+1-ratio,**opt)
    sinks=weight(w,'attn_sink')
    ctx=bf16(np.stack([attention_reference(q[b:b+1],np.concatenate((local[:,b],global_kv[:,b])),
                                           sinks,causal=False)[0] for b in range(32)]).astype('f4'))
    flat=inverse_rotary(ctx,positions,**opt).reshape(32,-1)
    oa=project_grouped_bf16_activation(flat,weight(out,'attn_wo_a'),weight(out,'attn_wo_a_scale'),8)
    ob=project_bf16_activation(oa,weight(out,'attn_wo_b'),weight(out,'attn_wo_b_scale'))
    residual=expand(ob,x,post,comb)
    final=norm(collapse(residual,pre),weight(out,'ffn_norm'),1e-20)
    fpre,fpost,fcomb,_=mixes(residual,*(weight(out,'hc_ffn_'+n) for n in ('fn','scale','base')))
    gold=dict(moe_input=final,attention_residual=residual,ffn_pre=fpre,ffn_post=fpost,ffn_comb=fcomb)
    tail=root/'tail';names=list(report(tail)['outputs']);metrics={}
    core=report(root/'core')
    indexdir=step_dir(a,index)/'indexer'
    published=report(indexdir)
    assert (published['layer'],published['batch'],published['position'])==(index,32,pos)
    for b in range(32):
        np.testing.assert_array_equal(np.load(indexdir/f'actual.indices{b}.npy'),(cfg['sliding_window']+np.arange(length))[None,:])
    assert report(tail)['context_sha256']==digest(root/'core/actual.context.npy')
    assert all(digest(Path(p))==h for p,h in core['producer_sha256'].items())
    shared_cache={}
    if owner!=a.layer:
        source=report(global_folder)
        assert (source['layer'],source['batch'],source['position'])==(owner,32,pos)
        producer=global_folder/f"actual.{source['outputs'].index('cache')}.bin"
        consumer=root/'core/global.bin'
        assert producer.stat().st_size==length*32*512*2
        assert digest(producer)==digest(consumer)
        last=read_bf16(consumer,(length,32,512))[-1]
        shared_cache=dict(source=str(producer),input=str(consumer),sha256=digest(consumer),
                          valid_rows_per_request=length,distinct_last_rows=len(np.unique(last,axis=0)),
                          index_source=str(indexdir),verified_request_indices=32)
    for name,g in gold.items():
        actual=read_bf16(tail/f'actual.{names.index(name)}.bin',(g.size//32,32)).T.reshape(g.shape)
        metrics[name]=check(actual,g)
        if name=='moe_input':requests=[check(row,v) for row,v in zip(actual,g)]
    engram_checks={}
    if with_engram:
        folder=root/'engram'
        s=report(folder)
        assert s['device_lookup'] and int(s['runtime']['table_input_rows'])==32*24
        assert Path(s['table_manifest']).resolve()==(root/'lookup/table_input.txt').resolve()
        ids=np.fromfile(root/'lookup/ids.bin','<u8').reshape(32,24)
        for b in range(32):
            history=np.fromfile(root/f'lookup/requests/{b}/rows.bin','<u8').reshape(-1,24)
            assert len(history)==pos+1
            np.testing.assert_array_equal(history[-1],ids[b])
            if a.step>1:
                prev=root.parent/f'step{a.step-1}/lookup/requests/{b}/rows.bin'
                np.testing.assert_array_equal(history[:-1].ravel(),np.fromfile(prev,'<u8'))
        gate=np.fromfile(folder/'actual.1.bin','<f4').reshape(4,32).T
        gold_gate=np.load(folder/'gate.expected.npy')
        assert np.isfinite(gate).all() and np.max(np.abs(gate-gold_gate))<s['limits']['gate_max_abs']
        per_request=[check(value,expected) for value,expected in zip(read_bf16(entry/'x.bin',x.shape),x)]
        engram_checks=dict(index_rows=int(ids.size),unique_index_sets=len(np.unique(ids,axis=0)),
                           host_hash=True,matched_request_histories=32,entry_input_bit_exact=True,
                           gate_max_abs=float(np.max(np.abs(gate-gold_gate))),request_residual=per_request)
    stages=(['engram'] if with_engram else [])+['entry','norm','qkv']+(['global'] if a.layer==owner else [])+(['indexer'] if a.layer==index else [])+['core','tail']
    end=0;bounds={};icu={};timings={}
    with (root/'runtime.pipeline.csv').open('w',newline='') as dest:
        for name in stages:
            folder=root/name;s=report(folder);assert s['raw_macro'] and int(s['runtime']['host_operations'])==0
            with (folder/'runtime.pipeline.csv').open(newline='') as src:
                rows=csv.DictReader(src)
                if not end:writer=csv.DictWriter(dest,fieldnames=rows.fieldnames);writer.writeheader()
                for row in rows:
                    for key in ('start','end'):row[key]=int(row[key])+end
                    row['detail']=name+' '+row['detail'];writer.writerow(row)
            stop=end+s['timing']['trace_end_exclusive'];bounds[name]=[end,stop];end=stop
            timings[name]=s['timing']
            icu[name]=str(folder/'runtime_icu_programs')
    passed(root,dict(layer=a.layer,batch=32,sequence=1,position=pos,next_position=pos+1,
        raw_macro=True,scope='B32 pre-MoE, separate raw-macro programs, common S32 prefix forked into 32 independent requests',
        metrics=metrics,request_moe_input=requests,global_kv_owner=owner,index_owner=index,
        shared_cache_handoff=shared_cache,previous_device_state=check_previous_state(a,root,pos,owner,ratio),engram=engram_checks,
        window_cache_bits_exact=core['window_history_and_current_bits_exact'],
        global_fp4_comparison=core['global_fp4_difference'],
        indexer_fp4_comparison=published['fp4_comparison'],device_indices_match_requests=32,
        command=['python','compiler/tests/deepseek_v41_decoder_batch_test.py','--layer',str(a.layer),
                 '--step',str(a.step),'--build-dir',str(a.build_dir.resolve()),'--results',str(a.results.resolve())]+
                (['--run-root',str(a.run_root.resolve())] if getattr(a,'run_root',None) else [])+
                (['--hash-runtime',str(a.hash_runtime.resolve())] if with_engram else []),
        compress_ratio=ratio,valid_global_rows=length,
        limits=dict(relative_l2=.01,cosine=.9999),precision='BF16 activations and cache, official FP8 projection weights, FP32 accumulation',
        stage_intervals=bounds,icu=icu,timings=timings,timing=dict(trace_end_exclusive=end,
            cold_cycles_through_compute=sum(t['cold_cycles_through_compute'] for t in timings.values()),
            diagnostic_readback_cycles=sum(t['diagnostic_readback_cycles'] for t in timings.values()))))
