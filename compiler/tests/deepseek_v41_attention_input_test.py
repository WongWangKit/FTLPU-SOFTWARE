"""Layer-0 hc_pre interface -> shared attention input/QKV/RoPE lowering.

Python supplies logical tensors and independent references only. The returned
normalized tensor is a diagnostic checkpoint, not a host input to projection.
"""
from device_target import sxm_architecture
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_qkv_norm_test import run, trace_times, bf16_input
from deepseek_v41_qkv_reference import REVISION, tensor, project_bf16_activation, project_grouped_bf16_activation, rope
from import_hf_decoder_layer import bf16, bf16_bits, read_bf16
from deepseek_v41_native_rope_test import validate_rotary_pipeline
from deepseek_v41_swa_core_test import reference as swa_reference


def metrics(actual, expected):
    a=actual.astype('f8').ravel();b=expected.astype('f8').ravel()
    return dict(relative_l2=float(np.linalg.norm(a-b)/np.linalg.norm(b)),
                cosine=float(np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),
                finite=bool(np.isfinite(a).all()),max_absolute_error=float(np.max(np.abs(a-b))))


def check_icu_export(directory, *, require_mxm=True):
    """Validate every loaded image, including the MEM transport store."""
    counts = {}
    images = {}
    with (directory / 'index.csv').open(newline='') as stream:
        index = list(csv.DictReader(stream))
    for entry in index:
        with (directory / entry['file']).open(newline='') as stream:
            rows = list(csv.DictReader(line for line in stream if not line.startswith('#')))
        word_bytes = 16 if entry['resource'].startswith('mxm_') else 12
        groups = {}
        native_images = set()
        for row in rows:
            if 'encoding=packed_macro' in row['details']:
                counts[row['opcode']] = counts.get(row['opcode'], 0) + 1
                assert row['pc_word'] == row['imem_words'] == ''
                assert row['raw_words'].startswith('file:')
                groups.setdefault(row['raw_words'][5:], []).append(row)
            else:
                match = re.search(r'(?:^| )imem_file=(\S+)', row['details'])
                assert match, ('missing physical image', entry, row)
                native_images.add(match.group(1))
        loaded_words = 0
        for name in set(groups) | native_images:
            image = (directory / name).read_bytes()
            assert len(image) % word_bytes == 0
            words = len(image) // word_bytes
            loaded_words += words
            if name in groups:
                control = int.from_bytes(image[:4], 'little')
                assert control & 15 == 7
                assert (control >> 4) & 0xffffff == len(groups[name])
            images[name] = dict(bytes=len(image), physical_words=words,
                                decoded_domains=len(groups.get(name, [])))
        assert loaded_words == int(entry['imem_words']), (entry, loaded_words)
    streams = {}
    native = directory / 'native_mxm_runs.csv'
    if native.is_file():
        with native.open(newline='') as stream:
            for row in csv.DictReader(stream):
                unit = int(row['unit'])
                assert int(row['start']) > 0 and int(row['count']) > 0 and int(row['interval']) > 0
                streams.setdefault(unit, set()).add(row['stream'])
        assert streams and all({'load', 'compute', 'backend'} <= s for s in streams.values())
    assert images or streams, 'no loaded ICU images'
    if require_mxm:
        assert streams or (counts.get('MXM_LOAD_MACRO', 0) > 0 and counts.get('MXM_COMPUTE_MACRO', 0) > 0)
    result = dict(status='passed', opcode_domains=counts, physical_images=images,
                  native_mxm_streams={k: sorted(v) for k,v in streams.items()})
    (directory / 'macro_export_validation.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','package','norm-package','model-config','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--tokens',type=int,choices=(1,32,128,160),default=32)
    p.add_argument('--prefill-dir',type=Path,help='Actual same-target seq32 SWA outputs for a stateful decode step')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--final-output-only',action='store_true',help='Export terminal tensors (including next-sublayer mHC pre); do not pin diagnostic checkpoints in SRAM')
    p.add_argument('--reference-only',action='store_true',help='Write logical inputs and independent references without compilation or execution')
    p.add_argument('--validate-existing',action='store_true',help='Recheck an existing actual run only after all source/binary/target/executable hashes match')
    p.add_argument('--execute-existing',action='store_true',help='Rerun a hash-verified compiled program with the current runner, without lowering again')
    p.add_argument('--with-qkv-norm',action='store_true',help='Append the two real post-projection RMSNorm operators')
    p.add_argument('--with-qb-rope',action='store_true',help='Also append Q_B and Q/KV partial RoPE; implies --with-qkv-norm')
    p.add_argument('--rope-tile-overlap',action='store_true',help='Overlap the wide SXM tiles with the VXM RoPE computation')
    p.add_argument('--with-swa-core',action='store_true',help='Append shared planar causal SWA with sink; stops before inverse RoPE')
    p.add_argument('--with-inverse-rope',action='store_true',help='Append context inverse RoPE; implies --with-swa-core, stops before output projection')
    p.add_argument('--with-o-a',action='store_true',help='Append grouped output projection O_A; implies --with-inverse-rope, stops before O_B')
    p.add_argument('--with-o-b',action='store_true',help='Append O_B to complete the attention output; excludes mHC and FFN')
    p.add_argument('--mhc-weights',type=Path,help='Include real layer-0 mHC pre/mixes/post around the full attention')
    p.add_argument('--swa-package',type=Path,help='Imported layer-0 sink provenance and weights')
    p.add_argument('--allow-layout-copies',action='store_true',help='Record the unoptimized layout baseline; numerical limits stay unchanged')
    a=p.parse_args();a.with_o_b|=bool(a.mhc_weights);a.with_o_a|=a.with_o_b;a.with_inverse_rope|=a.with_o_a;a.with_swa_core|=a.with_inverse_rope;a.with_qb_rope|=a.with_swa_core;a.with_qkv_norm|=a.with_qb_rope
    tokens=a.tokens
    position=32 if a.prefill_dir else 0
    if a.prefill_dir:assert tokens==1 and a.with_swa_core and not a.with_inverse_rope
    out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    assert not (a.validate_existing and a.execute_existing)
    previous=json.loads((out/'summary.json').read_text()) if (a.validate_existing or a.execute_existing) else None
    pkg=a.package.resolve();norm_pkg=a.norm_package.resolve()
    meta=json.loads((pkg/'weights/provenance.json').read_text())
    norm_meta=json.loads((norm_pkg/'weights/provenance.json').read_text())
    digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert meta['revision']==norm_meta['revision']==REVISION
    assert meta['config_sha256']==norm_meta['config_sha256']==digest(a.model_config)
    config=json.loads(a.model_config.read_text())['text_config'];hidden=config['hidden_size']
    assert hidden==5120
    epsilon=config['rms_norm_eps'];x=np.load(pkg/'reference/x.npy',allow_pickle=False)
    bf16_input(x,(32,hidden))
    if tokens<32:x=x[:tokens].copy()
    if tokens>32:
        extra=bf16(np.random.default_rng(411116).normal(0,.5,(tokens-32,hidden)).astype('f4'))
        x=np.concatenate([x,extra])
    gamma=tensor(norm_pkg/'weights',norm_meta,'attn_norm','BF16',(hidden,))
    model=Model(out,quantize_activation=False)
    if a.mhc_weights:
        from deepseek_v41_mhc_test import reference as mhc_reference, expand as mhc_expand
        mhc_meta=json.loads((a.mhc_weights/'provenance.json').read_text())
        assert mhc_meta['revision']==REVISION and mhc_meta['layer']==0 and mhc_meta['branch']=='attn'
        mhc_params={}
        for role in ('fn','scale','base'):
            entry=mhc_meta['tensors'][role];path=a.mhc_weights/entry['file']
            assert digest(path)==entry['sha256']
            mhc_params[role]=read_bf16(path,entry['shape'])
            model.input('mhc_'+role,mhc_params[role])
        residual=np.repeat(x[:,None,:],4,axis=1)
        incoming=np.zeros((tokens,4),dtype='f4');incoming[:,0]=1
        model.input('mhc_residual',residual);model.input('mhc_incoming_pre',incoming)
        model.op('hc_pre_output','hc_pre',['mhc_residual','mhc_incoming_pre'],x.shape,generic=True)
        mhc_names=['mhc_pre','mhc_post','mhc_comb','mhc_projection']
        for name,shape in zip(mhc_names,[(tokens,4),(tokens,4),(tokens,4,4),(tokens,24)]):model.types[name]=model.ty(shape)
        operands=['mhc_residual','mhc_fn','mhc_scale','mhc_base']
        model.ops.append(', '.join('%'+n for n in mhc_names)+' = "ftlpu.kernel.hc_mixes"('+','.join('%'+n for n in operands)+') '
            '{iterations=20:i64,epsilon=1.000000e-06:f32,norm_epsilon=1.000000e-20:f32,ftlpu.logical_name="mhc_mixes"} : ('+
            ','.join(model.types[n] for n in operands)+') -> ('+','.join(model.types[n] for n in mhc_names)+')')
        mhc_gold=mhc_reference(residual,mhc_params['fn'],mhc_params['scale'],mhc_params['base'])
    else:model.input('hc_pre_output',x)
    model.input('gamma',gamma)
    y=model.op('attention_rmsnorm','rms_norm',['hc_pre_output','gamma'],x.shape,
               f'axis=1:i64,epsilon={epsilon:.9e}:f32')
    xd=x.astype('f8')
    normalized=bf16((xd/np.sqrt(np.mean(xd*xd,axis=1,keepdims=True)+epsilon)*gamma).astype('f4'))
    outputs=[y];gold=[normalized];weights=[];norm_weights=[]
    for name,role,width in [('q_a','wq_a',1280),('kv_raw','wkv',512)]:
        w=tensor(pkg/'weights',meta,role,'F8_E4M3',(width,hidden))
        s=tensor(pkg/'weights',meta,role+'_scale','F8_E8M0',(width//32,hidden//32))
        model.input(role,w,'f8E4M3FN');model.input(role+'_scale',s,'f8E8M0FNU')
        outputs.append(model.projection(name,y,role,role+'_scale',tokens,width))
        gold.append(project_bf16_activation(normalized,w,s));weights.append((w,s))
    if a.with_qkv_norm:
        for i,(name,width) in enumerate([('q_norm',1280),('kv_norm',512)],1):
            g=tensor(pkg/'weights',meta,name,'BF16',(width,));norm_weights.append(g)
            model.input(name+'_gamma',g)
            outputs.append(model.op(name,'rms_norm',[outputs[i],name+'_gamma'],(tokens,width),
                                    f'axis=1:i64,epsilon={epsilon:.9e}:f32'))
            v=gold[i].astype('f8')
            gold.append(bf16((v/np.sqrt(np.mean(v*v,axis=1,keepdims=True)+epsilon)*g).astype('f4')))
    if a.with_qb_rope:
        assert config['q_lora_rank']==1280 and config['head_dim']==512
        assert config['num_attention_heads']==64 and config['qk_rope_head_dim']==64
        assert config['rope_theta']==10000 and config['compress_ratios'][0]==0
        w=tensor(pkg/'weights',meta,'wq_b','F8_E4M3',(32768,1280))
        s=tensor(pkg/'weights',meta,'wq_b_scale','F8_E8M0',(1024,40));qb_weights=(w,s)
        model.input('wq_b',w,'f8E4M3FN');model.input('wq_b_scale',s,'f8E8M0FNU')
        qb=model.projection('q_b',outputs[3],'wq_b','wq_b_scale',tokens,32768)
        qr=model.rotary('q_rope',model.reshape('q_heads',qb,(tokens,64,512)),64,position=position)
        kr=model.rotary('kv_rope',model.reshape('kv_head',outputs[4],(tokens,1,512)),1,position=position)
        outputs.extend([qb,model.reshape('q_rope_out',qr,(tokens,32768)),model.reshape('kv_rope_out',kr,(tokens,512))])
        qb_gold=project_bf16_activation(gold[3],w,s)
        gold.extend([qb_gold,rope(qb_gold.reshape(tokens,64,512),64,10000,position=position).reshape(tokens,32768),
                     rope(gold[4].reshape(tokens,1,512),64,10000,position=position).reshape(tokens,512)])
    if a.with_swa_core:
        assert a.swa_package and config['sliding_window']==128
        sink_meta=json.loads((a.swa_package/'weights/provenance.json').read_text())
        assert sink_meta['revision']==REVISION and sink_meta['config_sha256']==digest(a.model_config)
        sink_file=a.swa_package/'weights/attn_sink.bin'
        assert digest(sink_file)==sink_meta['tensors']['attn_sink']['sha256']
        sinks=np.fromfile(sink_file,'<f4');assert sinks.shape==(64,) and np.isfinite(sinks).all()
        q=model.reshape('swa_query',qr,(1,tokens,64,512));kv=model.reshape('swa_kv',kr,(1,tokens,1,512))
        cache_gold=gold[7]
        if a.prefill_dir:
            history_dir=a.prefill_dir.resolve()
            prefill=json.loads((history_dir/'summary.json').read_text())
            assert prefill['status']=='passed' and prefill['sequence']==32
            assert prefill['signatures']['target']==digest(a.target_config),'cache must come from the same physical target'
            history=read_bf16(history_dir/'actual.7.bin',(32,512));assert np.count_nonzero(history)
            model.input('past_kv',history)
            sources=[0]*(32*512)+[1]*512;indices=list(range(32*512))+list(range(512))
            kv=model.op('next_kv','indexed_view',['past_kv',outputs[7]],(33,512),
                'sources=array<i64:'+','.join(map(str,sources))+'>,indices=array<i64:'+','.join(map(str,indices))+'>',generic=True)
            next_kv=kv;kv=model.reshape('swa_cached_kv',kv,(1,33,1,512))
            cache_gold=np.concatenate([history,gold[7]])
        context=model.op('swa','dense_attention',[q,kv,kv],(1,tokens,64,512),
            f'scale={512**-.5:.9e}:f32,causal=true,query_position={position}:i64,sliding_window=128:i64,'+
            'attention_sinks=array<f32:'+','.join(f'{v:.9e}' for v in sinks)+'>')
        outputs.append(model.reshape('swa_context',context,(tokens,32768)))
        gold.append(swa_reference(gold[6].reshape(tokens,64,512),cache_gold,sinks,window=128,query_position=position).reshape(tokens,32768))
        if a.prefill_dir:outputs.append(next_kv);gold.append(cache_gold)
    if a.with_inverse_rope:
        rotated=model.rotary('context_inverse_rope',model.reshape('context_heads',context,(tokens,64,512)),64,True)
        outputs.append(model.reshape('context_inverse_rope_out',rotated,(tokens,32768)))
        gold.append(rope(gold[8].reshape(tokens,64,512),64,10000,inverse=True).reshape(tokens,32768))
    if a.with_o_a:
        assert config['o_groups']==8 and config['o_lora_rank']==1024
        w=tensor(a.swa_package/'weights',sink_meta,'wo_a','F8_E4M3',(8192,4096))
        ws=tensor(a.swa_package/'weights',sink_meta,'wo_a_scale','F8_E8M0',(256,128))
        oa_weights=(w,ws)
        model.input('wo_a',w,'f8E4M3FN');model.input('wo_a_scale',ws,'f8E8M0FNU')
        outputs.append(model.projection('o_a',outputs[9],'wo_a','wo_a_scale',tokens,8192,groups=8))
        gold.append(project_grouped_bf16_activation(gold[9],w,ws,8))
    if a.with_o_b:
        w=tensor(a.swa_package/'weights',sink_meta,'wo_b','F8_E4M3',(5120,8192))
        ws=tensor(a.swa_package/'weights',sink_meta,'wo_b_scale','F8_E8M0',(160,256))
        ob_weights=(w,ws)
        model.input('wo_b',w,'f8E4M3FN');model.input('wo_b_scale',ws,'f8E8M0FNU')
        outputs.append(model.projection('o_b',outputs[10],'wo_b','wo_b_scale',tokens,5120))
        gold.append(project_bf16_activation(gold[10],w,ws))
    if a.mhc_weights:
        model.op('mhc_expanded','hc_post',['o_b','mhc_residual','mhc_post','mhc_comb'],residual.shape,generic=True)
        for name,value in zip(mhc_names+['hc_pre_output','mhc_expanded'],mhc_gold+[x,mhc_expand(gold[11],residual,mhc_gold[1],mhc_gold[2])]):
            flat=model.reshape(name+'_flat',name,(tokens,int(np.prod(value.shape[1:]))))
            outputs.append(model.op(name+'_token_columns','transpose',[flat],(int(np.prod(value.shape[1:])),tokens),'permutation=array<i64:1,0>',generic=True))
            gold.append(value.reshape(tokens,-1).T)
    terminal_indices=([12,len(outputs)-1] if a.mhc_weights else [len(outputs)-1])
    selected_outputs=[outputs[i] for i in terminal_indices] if a.final_output_only else outputs
    selected_gold=[gold[i] for i in terminal_indices] if a.final_output_only else gold
    if a.final_output_only:
        # Diagnostic transpose views are not part of the model computation.
        discarded={n for n in outputs if n not in selected_outputs and n.endswith('_token_columns')}
        model.ops=[op for op in model.ops if not any(op.startswith('%'+n+' =') for n in discarded)]
    model.write(selected_outputs,rope_tile_overlap=a.rope_tile_overlap)
    if a.mhc_weights:
        kernel=out/'kernel.mlir'
        kernel.write_text(kernel.read_text().replace('module attributes {','module attributes {ftlpu.native_output_pieces=true,',1))
    for name,value in zip(outputs,gold):np.save(out/(name+'.expected.npy'),value)
    limit=dict(relative_l2=.01,cosine=.9999,projection_local_bf16_bit_mismatches=0,
               rope_local_relative_l2=.001,rope_prefix_bit_mismatches=0,swa_local_relative_l2=.01)
    record=dict(status='preparing',scope='attention RMSNorm, Q_A/KV projections'
        +(' and Q_A/KV RMSNorm' if a.with_qkv_norm else '')
        +(', Q_B and Q/KV partial RoPE' if a.with_qb_rope else '')
        +(', causal SWA core with sink' if a.with_swa_core else '')
        +(', context inverse RoPE' if a.with_inverse_rope else '')
        +(', grouped output projection O_A' if a.with_o_a else '')
        +(', output projection O_B' if a.with_o_b else '')+' only; hc_pre fixture',
        batch=1,sequence=tokens,input_shape=list(x.shape),outputs={n:list(v.shape) for n,v in zip(selected_outputs,selected_gold)},
        final_output_only=a.final_output_only,
        diagnostic_outputs=outputs[:11] if a.with_o_b else outputs[:10] if a.with_o_a else outputs[:9] if a.with_inverse_rope else outputs[:8] if a.with_swa_core else outputs[:6] if a.with_qb_rope else outputs[:3] if a.with_qkv_norm else [y],
        persistent_state=None,revision=REVISION,raw_macro=True,rope_tile_overlap=a.rope_tile_overlap,
        allow_layout_copies=a.allow_layout_copies,
        precision='BF16 X/gamma/normalized/output; original E4M3FN weights + E8M0 block32 scales '
                  'dequantized to BF16 at MXM IW; FP32 RMSNorm and ordered K32 projection accumulation',
        epsilon=epsilon,limits=limit,input_sha256=(digest(pkg/'reference/x.npy') if tokens==32
            else hashlib.sha256(bf16_bits(x).tobytes()).hexdigest()),
        weight_sha256={role:item['sha256'] for role,item in meta['tensors'].items()
                       if role in ('wq_a','wq_a_scale','wkv','wkv_scale')
                           or (a.with_qkv_norm and role in ('q_norm','kv_norm'))
                           or (a.with_qb_rope and role in ('wq_b','wq_b_scale'))},
        gamma_sha256=norm_meta['tensors']['attn_norm']['sha256'],command=[sys.executable,*sys.argv])
    if a.final_output_only:
        record['diagnostic_outputs']=[]
        record['local_validation']='separate operator/checkpoint tests; this run checks end-to-end output'
    if a.with_qb_rope:
        record['rope']=dict(heads_q=64,heads_kv=1,head_dim=512,rotary_dim=64,
                           rotary_offset=448,theta=10000,positions=[position,position+tokens-1],yarn=False)
    if a.with_swa_core:
        record['swa']=dict(query_heads=64,kv_heads=1,head_dim=512,window=128,query_position=position,
            sink_sha256=digest(sink_file),cache_writeback=bool(a.prefill_dir),inverse_rope=a.with_inverse_rope,output_projection=False)
        if a.prefill_dir:record['persistent_state']=dict(source=str(history_dir),sha256=digest(history_dir/'actual.7.bin'),shape=[33,512])
    if a.with_o_a:
        record['o_a']=dict(groups=8,input_shape=[tokens,32768],output_shape=[tokens,8192],
            per_group_k=4096,per_group_n=1024,output_projection_o_b=False)
        record['weight_sha256'].update({role:sink_meta['tensors'][role]['sha256'] for role in ('wo_a','wo_a_scale')})
    if a.with_o_b:
        record['swa']['output_projection']=True
        record['o_a']['output_projection_o_b']=True
        record['o_b']=dict(input_shape=[tokens,8192],output_shape=[tokens,5120])
        record['weight_sha256'].update({role:sink_meta['tensors'][role]['sha256'] for role in ('wo_b','wo_b_scale')})
    if previous:
        record['validation_command']=record['command'];record['command']=previous['command']
    if a.mhc_weights:
        record['scope']='Layer-0 attention sublayer: mHC pre/mixes, RMSNorm, SWA through O_B, mHC post; no FFN/cache writeback'
        record['input_shape']=[tokens,4,5120]
        record['logical_output_shape']=[tokens,4,5120]
        record['mhc']=dict(fixture='layer0-entry: repeated embedding and incoming one-hot',sinkhorn_iterations=20,
            pre_semantics='Generated pre is for the next sublayer; current hc_pre uses incoming_pre',
            weights={k:v['sha256'] for k,v in mhc_meta['tensors'].items()},
            precision='BF16 parameters/input/output; FP32 projection, normalization and Sinkhorn intermediates')
        record['weight_sha256'].update({'mhc_'+k:v['sha256'] for k,v in mhc_meta['tensors'].items()})
        record['mhc']['residual_sha256']=digest(out/'mhc_residual.bin')
        record['mhc']['incoming_pre_sha256']=digest(out/'mhc_incoming_pre.bin')
    ext='.exe' if os.name=='nt' else '';exe=lambda area,name:a.build_dir.resolve()/area/(name+ext)
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture(a.target_config),
               FTLPU_GRAPH_PROGRESS='1',FTLPU_SESSION_PROGRESS='1')
    try:
        if a.reference_only:
            record['status']='reference_only'
            return
        if not (a.validate_existing or a.execute_existing):
            record['status']='compiling';(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
            run([exe('compiler','ftlpu-compile'),'--input',out/'kernel.mlir','--input-stage','kernel',
                 '--target-config',a.target_config.resolve(),'--icu-compression','raw-macro','--mxm-execution','ws',
                 '--output',out/'program.ftlpu'],out/'compile.log',env)
        plan=json.loads((out/'graph_plan.json').read_text());roles={}
        source={}
        if tokens==32:
            assert sum(n['name']=='attention_rmsnorm' for n in plan['nodes'])==1
            for name,width in [('q_a',1280),('kv_raw',512)]:
                nodes=[n for n in plan['nodes'] if n['name'].startswith(name+'.')]
                tasks=[t for n in nodes for t in n.get('native_projections',[])]
                assert tasks and sum(t['n'] for t in tasks)==width
                assert all(t['kind']=='linear' and t['m']==32 and t['k']==hidden
                           and t['rhs_scale_block_count']==t['n']//32*(hidden//32) for t in tasks)
                roles[name]=dict(pages=len(tasks),full_k=hidden,columns=width,
                                input_reused=[n.get('projection_input_reused') for n in nodes])
            assert not any('.qdq' in n['name'] for n in plan['nodes'])
            if a.with_o_a:
                pages=[n for n in plan['nodes'] if n['name'].startswith('o_a.group')]
                tasks=[t for n in pages for t in n.get('native_projections',[])]
                assert tasks and sum(t['n'] for t in tasks)==8192
                assert all(t['kind']=='linear' and t['m']==32 and t['k']==4096 and
                    t['rhs_scale_block_count']==t['n']//32*128 for t in tasks)
                native=[p for n in pages for p in n.get('access_plans',[])
                        if p.get('strategy')=='projection_native_addresses']
                assert len(native)==len(pages) and sum(p['copied_vectors'] for p in native)==32768
                assert sum(not p['replica_reused'] for p in native)==8
                oa_copies=[c for c in plan['linker_mem_transports'] if c['phase'].startswith('o_a.')]
                assert oa_copies and all(c['reason']=='projection_remote_replication' and not c['local_tap'] for c in oa_copies)
                assert sum(c['vectors'] for c in oa_copies)==32768
                roles['o_a']=dict(groups=8,pages=len(tasks),full_k=4096,columns=8192,
                    native_input_access=native,remote_replication_bytes=32768*64)
            if a.with_o_b:
                pages=[n for n in plan['nodes'] if n['name'].startswith('o_b.')]
                tasks=[t for n in pages for t in n.get('native_projections',[])]
                assert tasks and sum(t['n'] for t in tasks)==5120
                assert all(t['kind']=='linear' and t['m']==32 and t['k']==8192 and
                    t['rhs_scale_block_count']==t['n']//32*256 for t in tasks)
                native=[p for n in pages for p in n.get('access_plans',[])
                        if p.get('strategy')=='projection_native_addresses']
                if native:
                    assert len(native)==len(pages)
                    assert native[0]['copied_vectors']==8192 and native[0]['direct_vectors']==8192
                    assert all(p['replica_reused'] and p['copied_vectors']==0 for p in native[1:])
                    copies=[c for c in plan['linker_mem_transports'] if c['phase'].startswith('o_b.')]
                    assert sum(c['vectors'] for c in copies)==8192
                    assert all(c['reason']=='projection_remote_replication' and not c['local_tap'] for c in copies)
                else:
                    assert all(n['projection_input_reused'] for n in pages[1:])
                roles['o_b']=dict(pages=len(tasks),full_k=8192,columns=5120,input_prepared_once=True,
                    native_input_access=native)
            if a.with_qb_rope:
                tasks=[t for n in plan['nodes'] if n['name'].startswith('q_b.') for t in n.get('native_projections',[])]
                assert tasks and sum(t['n'] for t in tasks)==32768
                assert all(t['kind']=='linear' and t['m']==32 and t['k']==1280
                           and t['rhs_scale_block_count']==t['n']//32*40 for t in tasks)
                roles['q_b']=dict(pages=len(tasks),full_k=1280,columns=32768)
                rotary=[n for n in plan['nodes'] if n.get('native_planar_rotary')]
                if a.rope_tile_overlap:
                    assert rotary and all(n.get('tile_pipeline') for n in rotary)
                    record['pipeline_structure']=validate_rotary_pipeline(plan,True)
                if not a.allow_layout_copies:
                    assert rotary and sum(n['transpose_input_vectors'] for n in rotary)==32*(65+64*int(a.with_inverse_rope))*2
                    assert all(n['intermediate_product_mem_writes']==0 for n in rotary)
                    assert not any('pair_rotation' in n['name'] for n in plan['nodes'])
                record['rotary_schedule']=dict(groups=rotary,cycles=sum(n['end']-n['start'] for n in rotary),
                    intermediate_product_mem_writes=sum(n['intermediate_product_mem_writes'] for n in rotary))
            schedule=(out/'decoder_layer.schedule.mlir').read_text()
            assert 'distributed_16' not in schedule,'distributed16 storage is not authorized'
            if a.with_swa_core:
                assert 'fp16_value_x16' not in schedule
                core_nodes=[n for n in plan['nodes'] if n.get('attention_core_schedule')=='flash_tile_pipeline']
                assert core_nodes and len(core_nodes)<=32
                record['swa_schedule']=dict(groups=core_nodes,
                    compute_cycles=sum(n['nominal_end']-n['nominal_start'] for n in core_nodes))
            if not a.allow_layout_copies:
                copies=plan.get('linker_mem_transports',[])
                if a.with_qb_rope:
                    exports=[c for c in copies if c['reason']=='graph_result_export']
                    assert not exports, 'outputs must be gathered from native addresses'
                    assert not any(c['phase'].startswith('context_inverse_rope') for c in copies)
                    assert not any(c['phase'].startswith('q_b.') for c in copies)
                if a.with_qkv_norm:
                    # One inward read per native hemisphere, local tap + far write.
                    # This distributes column halves for full-width RMS reduction.
                    norm_copies=[c for c in copies if c['phase'] in ('q_norm','kv_norm')]
                    assert (a.with_qb_rope or len(copies)==4) and len(norm_copies)==4
                    assert all(c['route']=='passive_sr_multicast' and c['local_tap'] for c in norm_copies)
                    for name,width in [('q_norm',1280),('kv_norm',512)]:
                        rows=[c for c in copies if c['phase']==name]
                        assert len(rows)==2 and sum(c['vectors'] for c in rows)==width
                        assert sum(n['name']==name for n in plan['nodes'])==1
                else:
                    assert not copies, 'native layouts must not be copied'
            assert plan.get('native_output_archive_copies')==0
            source=next(n for n in plan['nodes'] if n['name']=='attention_rmsnorm')['direct_output_layouts'][0]
            operand_lines=[line for line in schedule.splitlines()
                           if re.search(r'name = "(?:q_a|kv_raw)\.page\d+\.operand"',line)]
            assert len(operand_lines)==6
            for line in operand_lines:
                for key in ('bank','base_row'):
                    assert f'{key} = {source[key]} : i64' in line
                assert f'hemisphere = "{source["hemisphere"]}"' in line
                assert f'kind = "{source["kind"]}"' in line
                assert f'slices = {source["slices"]}' in line
        elif tokens>32:
            expected={'q_a':(hidden,1280),'kv_raw':(hidden,512),'q_b':(1280,32768),'o_a':(4096,8192),'o_b':(8192,5120)}
            for name,(k,n) in expected.items():
                tasks=[t for node in plan['nodes'] if node['name'].startswith(name+'.') for t in node.get('native_projections',[])]
                assert tasks and sum(t['m']*t['n'] for t in tasks)==tokens*n,name
                assert all(t['m']==32 and t['k']==k and t['rhs_scale_block_count']==t['n']//32*(k//32) for t in tasks),name
                roles[name]=dict(pages=len(tasks),full_k=k,columns=n,token_tiles=tokens//32)
            assert not any('.qdq' in n['name'] for n in plan['nodes'])
            assert 'distributed_16' not in (out/'decoder_layer.schedule.mlir').read_text()
            assert plan.get('native_output_archive_copies')==0
        else:
            assert 'distributed_16' not in (out/'decoder_layer.schedule.mlir').read_text()
            roles['partial_tile']=dict(logical_rows=tokens,physical_mxm_rows=32)
        record.update(status='compiled_only',structure=dict(roles=roles,graph_nodes=len(plan['nodes']),
            linker_mem_transports=plan.get('linker_mem_transports',[]),
            native_output_archive_copies=plan.get('native_output_archive_copies'),activation_qdq_nodes=0,
            projection_inputs_alias_norm_output=True if tokens==32 else None,projection_input_placement=source),
            signatures={k:digest(v) for k,v in dict(kernel=out/'kernel.mlir',program=out/'program.ftlpu',
                target=a.target_config,compiler=exe('compiler','ftlpu-compile'),
                runner=exe('runtime','compiled_stage_file_runner'),exporter=exe('runtime','ftlpu_icu_program_export')).items()})
        if a.prepare_only:return
        if previous:
            compared=('kernel','program','target','compiler') if a.execute_existing else record['signatures'].keys()
            assert all(record['signatures'][key]==previous['signatures'][key] for key in compared),'existing compiled inputs or toolchain changed'
            assert record['input_sha256']==previous['input_sha256'] and record['weight_sha256']==previous['weight_sha256']
            assert record['gamma_sha256']==previous['gamma_sha256']
            if a.mhc_weights:
                for key in ('residual_sha256','incoming_pre_sha256'):
                    assert record['mhc'][key]==previous['mhc'][key]
        record['status']='executing';(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        if not a.validate_existing:
            run([exe('runtime','compiled_stage_file_runner'),out/'program.ftlpu',out/'inputs.txt',
                 out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
             '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        record['icu_export_validation']=check_icu_export(out/'runtime_icu_programs')
        actual=[read_bf16(out/f'actual.{i}.bin',v.shape) for i,v in enumerate(selected_gold)]
        measured={name:metrics(v,g) for name,v,g in zip(selected_outputs,actual,selected_gold)}
        if not a.final_output_only:
            if a.with_swa_core:
                local_cache=np.concatenate([history,actual[7]]) if a.prefill_dir else actual[7]
                local=swa_reference(actual[6].reshape(tokens,64,512),local_cache,sinks,window=128,query_position=position).reshape(tokens,32768)
                measured['swa_context']['swa_local']=metrics(actual[8],local)
                assert measured['swa_context']['swa_local']['relative_l2']<limit['swa_local_relative_l2']
                if a.prefill_dir:
                    assert np.array_equal(actual[9][:32],history),'historical KV changed'
                    assert np.array_equal(actual[9][32:],actual[7]),'new KV writeback changed'
                    record['history_bit_exact']=record['new_kv_writeback_bit_exact']=True
            if a.mhc_weights:
                assert np.array_equal(actual[16].T,x),'mHC initial one-hot must preserve input exactly'
                device_post=actual[13].T;device_comb=actual[14].T.reshape(tokens,4,4)
                local=mhc_expand(actual[11],residual,device_post,device_comb)
                record['mhc']['local_post']=metrics(actual[17].T.reshape(residual.shape),local)
                assert record['mhc']['local_post']['relative_l2']<limit['relative_l2'] and record['mhc']['local_post']['cosine']>limit['cosine']
                assert (device_comb>=0).all()
                assert max(np.max(abs(device_comb.sum(-1)-mhc_gold[2].sum(-1))),np.max(abs(device_comb.sum(-2)-mhc_gold[2].sum(-2))))<.01
            if a.with_o_a:
                local=project_grouped_bf16_activation(actual[9],*oa_weights,8)
                measured['o_a']['projection_local_bf16_bit_mismatches']=int(np.count_nonzero(bf16_bits(local)!=bf16_bits(actual[10])))
                measured['o_a']['projection_local_relative_l2']=metrics(actual[10],local)['relative_l2']
                assert measured['o_a']['projection_local_bf16_bit_mismatches']==0
            if a.with_o_b:
                local=project_bf16_activation(actual[10],*ob_weights)
                measured['o_b']['projection_local_bf16_bit_mismatches']=int(np.count_nonzero(bf16_bits(local)!=bf16_bits(actual[11])))
                measured['o_b']['projection_local_relative_l2']=metrics(actual[11],local)['relative_l2']
                assert measured['o_b']['projection_local_bf16_bit_mismatches']==0
            for i,(w,s) in enumerate(weights,1):
                local=project_bf16_activation(actual[0],w,s)
                measured[outputs[i]]['projection_local_bf16_bit_mismatches']=int(np.count_nonzero(
                    bf16_bits(local)!=bf16_bits(actual[i])))
                measured[outputs[i]]['projection_local_relative_l2']=metrics(actual[i],local)['relative_l2']
            for i,g in enumerate(norm_weights,1):
                v=actual[i].astype('f8')
                local=bf16((v/np.sqrt(np.mean(v*v,axis=1,keepdims=True)+epsilon)*g).astype('f4'))
                measured[outputs[i+2]]['norm_local']=metrics(actual[i+2],local)
            if a.with_qb_rope:
                local=project_bf16_activation(actual[3],*qb_weights)
                measured[outputs[5]]['projection_local_bf16_bit_mismatches']=int(np.count_nonzero(bf16_bits(local)!=bf16_bits(actual[5])))
                assert measured[outputs[5]]['projection_local_bf16_bit_mismatches']==0
                rotations=[(5,6,64,False),(4,7,1,False)]
                if a.with_inverse_rope:rotations.append((8,9,64,True))
                for source,dest,heads,inverse in rotations:
                    x=actual[source].reshape(tokens,heads,512);v=actual[dest].reshape(x.shape)
                    local=rope(x,64,10000,inverse=inverse,position=position)
                    check=dict(full=metrics(v,local),rotary_tail=metrics(v[...,448:],local[...,448:]),
                        prefix_bit_mismatches=int(np.count_nonzero(bf16_bits(x[...,:448])!=bf16_bits(v[...,:448]))),
                        token0_bit_mismatches=int(np.count_nonzero(bf16_bits(x[0])!=bf16_bits(v[0]))))
                    measured[outputs[dest]]['rope_local']=check
                    assert check['full']['relative_l2']<limit['rope_local_relative_l2'] and check['rotary_tail']['relative_l2']<limit['relative_l2']
                    assert check['prefix_bit_mismatches']==0
                    if position==0:assert check['token0_bit_mismatches']==0
        stats={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',(out/'execution.log').read_text().splitlines()[-1])}
        timing=trace_times(out/'runtime.pipeline.csv')
        timing['weight_page_wait_cycles']=stats['weight_page_runtime_wait_cycles']
        timing['imem_reload_cycles']=stats.get('imem_reload_cycles',0)
        timing['compute_cycles']=timing['invocation_cycles']-timing['weight_page_wait_cycles']-timing['imem_reload_cycles']
        timing['invocation_excluding_weight_page_wait_cycles']=timing['invocation_cycles']-timing['weight_page_wait_cycles']
        record.update(metrics=measured,runtime=stats,timing=timing,
            runtime_pipeline=str(out/'runtime.pipeline.csv'),runtime_icu_index=str(out/'runtime_icu_programs/index.csv'))
        assert stats['host_operations']==0 and stats['outputs']==len(selected_outputs)
        assert all(v['finite'] and v['relative_l2']<limit['relative_l2'] and v['cosine']>limit['cosine'] for v in measured.values()),measured
        if not a.final_output_only:
            assert all(measured[n]['projection_local_bf16_bit_mismatches']==0 for n in outputs[1:3]),measured
        assert all(v['norm_local']['relative_l2']<limit['relative_l2'] and v['norm_local']['cosine']>limit['cosine']
                   for v in measured.values() if 'norm_local' in v),measured
        record['status']='passed'
    except KeyboardInterrupt:
        record['status']='stopped_by_user';raise
    except Exception as exc:
        record.update(status='failed',error=str(exc));raise
    finally:
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)


if __name__=='__main__':main()
