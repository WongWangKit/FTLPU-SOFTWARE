"""Layer1 Engram -> attention/mHC -> MoE input, one compiler-owned program.

Only logical tensors and independent references are constructed in Python.
The incoming residual and pre mix are explicitly synthetic boundary fixtures.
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
from deepseek_v41_engram_test import reference as engram_reference
from deepseek_v41_mhc_test import reference as mixes_reference, collapse, expand, metric
from deepseek_v41_layer_swa import build_swa, check_decode_outputs, load_cache
from deepseek_v41_engram_batch_decode_test import prepare_forked_lookup
from deepseek_v41_qkv_norm_test import run, trace_times
from deepseek_v41_qkv_reference import REVISION, project_bf16_activation, project_grouped_bf16_activation
from import_hf_decoder_layer import bf16, read_bf16


def record_table_fixture(out, manifest, verify=False):
    lookup_dir=manifest.parent
    lines=manifest.read_text().splitlines()
    assert len(lines)==5 and lines[0] in ('BF16_ROW_TABLE_V1','BF16_ROW_TABLE_INDEXED_V1')
    files=[manifest]+[lookup_dir/name for name in lines[2:]]
    record={str(p.resolve()):dict(bytes=p.stat().st_size,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
    path=out/'table_fixture_manifest.json'
    if verify:
        assert json.loads(path.read_text())==record,'Table fixture changed since preparation'
    else:path.write_text(json.dumps(record,indent=2)+'\n')


def check_structure(out, graph):
    expected={'engram_projection':(6144,25600),'q_a':(5120,1280),
              'kv_raw':(5120,512),'q_b':(1280,32768),
              'o_a':(4096,8192),'o_b':(8192,5120)}
    roles={}
    for name,(k,n) in expected.items():
        tasks=[p for node in graph['nodes'] if node['name'].startswith(name+'.')
               for p in node.get('native_projections',[])]
        valid=bool(tasks) and sum(p['n'] for p in tasks)==n and all(
            p['kind']=='linear' and p['m']==32 and p['k']==k and p['n']%64==0
            and p['rhs_scale_block_count']==p['n']//32*(k//32) for p in tasks)
        roles[name]=dict(passed=valid,page_count=len(tasks),full_k=k,output_columns=n)
    groups=graph['projection_vector_overlap']
    result=dict(passed=all(r['passed'] for r in roles.values()) and len(groups)==64
        and all(g['status']=='enabled' for g in groups)
        and not any('.qdq' in n['name'] for n in graph['nodes'])
        and graph['native_output_archive_copies']==0,
        projections=roles,overlap_groups=len(groups),nodes=len(graph['nodes']),
        native_output_archive_copies=graph['native_output_archive_copies'])
    (out/'structure.json').write_text(json.dumps(result,indent=2)+'\n')
    assert result['passed'],result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','weights','engram-weights','lookup-dir','model-config','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--reuse-program',action='store_true')
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--table-manifest', type=Path, help='Row-table ingress manifest for the real C2C input')
    p.add_argument('--decode-batch32-from', type=Path, help='Verified layer-1 S32 or B32 device KV state')
    p.add_argument('--hash-runtime', type=Path, help='Directory containing ftlpu_engram_hash.exe')
    p.add_argument('--compiler', type=Path, help='Override the compiler executable')
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    assert not a.verify_only or a.reuse_program
    decode = a.decode_batch32_from is not None
    position, prior = 0, None
    lookup_dir = a.lookup_dir.resolve()
    if decode:
        if a.table_manifest or not a.hash_runtime:
            p.error('B32 decode requires --hash-runtime and builds its indexed table manifest')
        position, prior = load_cache(a.decode_batch32_from, 1)
        lookup_dir = prepare_forked_lookup(lookup_dir, a.hash_runtime.resolve(), out / 'lookup',
                                           position, a.decode_batch32_from)
    manifest_path = a.table_manifest or lookup_dir/'table_input.txt'
    record_table_fixture(out,manifest_path,a.reuse_program)
    config=json.loads(a.model_config.read_text())['text_config']
    assert config['compress_ratios'][1]==0 and 1 in config['engram_layer_ids']
    t,d=32,5120;eps=config['rms_norm_eps'];assert config['hidden_size']==d
    digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    meta=json.loads((a.weights/'provenance.json').read_text())
    emeta=json.loads((a.engram_weights/'provenance.json').read_text())
    assert meta['revision']==emeta['revision']==REVISION and meta['layer']==emeta['layer']==1
    assert meta['config_sha256']==digest(a.model_config)
    def load(root,manifest,role):
        e=manifest['tensors'][role];path=root/e['file'];assert digest(path)==e['sha256']
        if e['dtype']=='BF16':return read_bf16(path,e['shape'])
        return np.fromfile(path,'<f4' if e['dtype']=='F32' else 'u1').reshape(e['shape'])
    model=Model(out,quantize_activation=False);gold={};values={}
    def parameter(role,engram=False):
        if role in values:return values[role]
        root,manifest,key=(a.engram_weights,emeta,role[3:]) if engram else (a.weights,meta,role)
        value=load(root,manifest,key);dtype=manifest['tensors'][key]['dtype']
        model.input(role,value,{'BF16':'bf16','F32':'f32','F8_E4M3':'f8E4M3FN','F8_E8M0':'f8E8M0FNU'}[dtype])
        values[role]=value;return value
    rng=np.random.default_rng(411181 + (position+1 if decode else 0))
    x=bf16(rng.normal(0,.3,(t,4,d)).astype('f4')*np.array([.7,1.,1.3,1.6],dtype='f4')[None,:,None])
    incoming=bf16(rng.uniform(.1,.9,(t,4)).astype('f4'))
    model.input('residual_in',x);model.input('incoming_pre',incoming)
    lookup=read_bf16(lookup_dir/'lookup.expected.bf16.bin',(t,6144));model.input('lookup',lookup)
    ew,es=parameter('eg_wkv',True),parameter('eg_wkv_scale',True)
    eq,ek=parameter('eg_q_weight',True),parameter('eg_k_weight',True)
    egp=model.projection('engram_projection','lookup','eg_wkv','eg_wkv_scale',t,5*d)
    egref=project_bf16_activation(lookup,ew,es)
    gold['engram_projection']=egref
    for name,width,start in [('engram_key_flat',4*d,0),('engram_value',d,4*d)]:
        indices=[row*5*d+start+col for row in range(t) for col in range(width)]
        model.op(name,'indexed_view',[egp],(t,width),'sources=array<i64:'+','.join('0' for _ in indices)+'>,indices=array<i64:'+','.join(map(str,indices))+'>',generic=True)
    model.reshape('engram_key','engram_key_flat',(t,4,d))
    def multiple(names,shapes,dtypes,opcode,operands,attrs):
        for n,s,dt in zip(names,shapes,dtypes):model.types[n]=model.ty(s,dt)
        model.ops.append(','.join('%'+n for n in names)+' = "ftlpu.kernel.'+opcode+'"('+','.join('%'+n for n in operands)+') {'+attrs+'} : ('+','.join(model.types[n] for n in operands)+') -> ('+','.join(model.types[n] for n in names)+')')
    multiple(['engram_out','engram_gate'],[(t,4,d),(t,4)],['bf16','f32'],'engram_gate',
        ['residual_in','engram_key','engram_value','eg_q_weight','eg_k_weight'],
        'epsilon=1.0e-20:f32,clamp_min=1.0e-6:f32,ftlpu.logical_name="engram_gate"')
    eout,egate,_=engram_reference(x,egref[:,:4*d].reshape(t,4,d),egref[:,4*d:],eq,ek)
    gold.update(engram_out=eout,engram_gate=egate)
    def mixes(branch,source,reference):
        roles=['hc_'+branch+'_'+r for r in ('fn','scale','base')]
        params=[parameter(r) for r in roles]
        names=[branch+'_'+r for r in ('pre','post','comb','mix_projection')]
        multiple(names,[(t,4),(t,4),(t,4,4),(t,24)],['bf16']*4,'hc_mixes',[source]+roles,
            'iterations=20:i64,epsilon=1.0e-6:f32,norm_epsilon=1.0e-20:f32,ftlpu.logical_name="'+branch+'_hc_mixes"')
        refs=mixes_reference(reference,*params);gold.update(zip(names,refs));return names,refs
    an,ar=mixes('attn','engram_out',eout)
    model.op('attention_input','hc_pre',['engram_out','incoming_pre'],(t,d),generic=True)
    def normalize(name,source,reference,role):
        gamma=parameter(role)
        model.op(name,'rms_norm',[source,role],reference.shape,f'axis=1:i64,epsilon={eps:.9e}:f32')
        v=reference.astype('f8');g=bf16((v/np.sqrt(np.mean(v*v,axis=-1,keepdims=True)+eps)*gamma).astype('f4'))
        gold[name]=g;return g
    norm=normalize('attention_rmsnorm','attention_input',collapse(eout,incoming),'attn_norm')
    def project(name,source,reference,role,groups=1):
        w,s=parameter(role),parameter(role+'_scale')
        model.projection(name,source,role,role+'_scale',t,w.shape[0],groups=groups)
        g=project_grouped_bf16_activation(reference,w,s,groups) if groups>1 else project_bf16_activation(reference,w,s)
        gold[name]=g;return g
    qa=project('q_a','attention_rmsnorm',norm,'attn_wq_a')
    kv=project('kv_raw','attention_rmsnorm',norm,'attn_wkv')
    qn=normalize('q_norm','q_a',qa,'attn_q_norm');kn=normalize('kv_norm','kv_raw',kv,'attn_kv_norm')
    qb=project('q_b','q_norm',qn,'attn_wq_b')
    flat, iref, kref = build_swa(model, qb, kn, parameter, gold, prior, position)
    oa=project('o_a',flat,iref,'attn_wo_a',8);ob=project('o_b','o_a',oa,'attn_wo_b')
    model.op('attention_residual','hc_post',['o_b','engram_out',an[1],an[2]],(t,4,d),generic=True)
    residual=expand(ob,eout,ar[1],ar[2]);gold['attention_residual']=residual
    fn,fr=mixes('ffn','attention_residual',residual)
    model.op('ffn_input','hc_pre',['attention_residual',an[0]],(t,d),generic=True)
    normalize('moe_input','ffn_input',collapse(residual,ar[0]),'ffn_norm')
    model.reshape('kv_state','kv_rope',(t,512));gold['kv_state']=kref
    names=['moe_input','attention_residual','ffn_pre','ffn_post','ffn_comb','kv_state','engram_out','engram_gate','attn_pre','attn_post','attn_comb']
    names+=['engram_projection','attention_rmsnorm','q_a','kv_raw','q_norm','kv_norm','q_b','context_flat','o_a','o_b']
    column_outputs=set(names[:11])
    if decode:
        names.append('updated_cache')
    outputs=[]
    for name in names:
        np.save(out/(name+'.expected.npy'),gold[name])
        if name not in column_outputs:
            outputs.append(name)
            continue
        width=int(np.prod(gold[name].shape[1:]))
        flat=model.op(name+'_flat','reshape',[name],(t,width),dtype='f32' if name=='engram_gate' else 'bf16')
        outputs.append(model.op(name+'_columns','transpose',[flat],(width,t),'permutation=array<i64:1,0>',dtype='f32' if name=='engram_gate' else 'bf16',generic=True))
    model.write(outputs,rope_tile_overlap=True)
    kernel=out/'kernel.mlir';kernel.write_text(kernel.read_text().replace('module attributes {',
        'module attributes {ftlpu.native_output_pieces=true,ftlpu.projection_page_statistics=true,ftlpu.projection_consumer_overlap=true,',1))
    record=dict(status='preparing',scope='Layer1 Engram, full SWA/mHC and FFN mHC/input norm; excludes MoE/router/experts and post-MoE update',
        layer=1,sequence=t,input_shape=list(x.shape),fixture='synthetic unequal streams and non-one-hot incoming pre',
        precision='BF16 activation/mHC parameters and mix boundaries; official FP8 projection weights dequantized to BF16; FP32 accumulation and gate intermediates',
        persistent_state=dict(kv=[t,512],position=t,hash_history='host lookup fixture; last three compressed IDs'),
        outputs={n:list(gold[n].shape) for n in names},limits=dict(relative_l2=.01,cosine=.9999,engram_gate_max_abs=.002),
        raw_macro=True,command=[sys.executable,*sys.argv])
    if decode:
        record.update(batch=t, q_len=1, sequence=1, prior_position=position, next_position=position+1,
                      state_source=str(a.decode_batch32_from.resolve()),
                      persistent_state=dict(kv=[min(position+1,128),t,512], position=position+1,
                                            hash_history='forked common prefix, one independent host history per request'),
                      fixture='32 asymmetric synthetic four-stream residual inputs and non-one-hot incoming pre mixes; common token prefix')
    exe=lambda area,name:(a.compiler.resolve() if area=='compiler' and a.compiler else a.build_dir.resolve()/area/(name+'.exe'))
    record['execution_command']=[str(exe('runtime','compiled_stage_file_runner')),
        str(out/'program.ftlpu'),str(out/'inputs.txt'),str(out/'actual'),str(out/'runtime.pipeline.csv')]
    record['verification_only']=a.verify_only
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture(a.target_config),FTLPU_GRAPH_PROGRESS='1',FTLPU_SESSION_PROGRESS='1')
    try:
        record['status']='checking_program' if a.reuse_program else 'compiling'
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        sig={str(q.resolve()):digest(q) for q in (kernel,a.target_config,exe('compiler','ftlpu-compile'),
            exe('runtime','compiled_stage_file_runner'),exe('runtime','ftlpu_icu_program_export'),
            a.weights/'provenance.json',a.engram_weights/'provenance.json',manifest_path)}
        sig.update({str(Path(q).resolve()):digest(q) for q in model.files})
        manifest=out/'compile_manifest.json'
        if a.reuse_program:
            prepared=json.loads(manifest.read_text())
            assert prepared['signatures']==sig and prepared['program']==digest(out/'program.ftlpu')
        else:
            run([exe('compiler','ftlpu-compile'),'--input',kernel,'--input-stage','kernel','--target-config',a.target_config.resolve(),
                '--icu-compression','raw-macro','--mxm-execution','ws','--output',out/'program.ftlpu'],out/'compile.log',env)
            manifest.write_text(json.dumps(dict(signatures=sig,program=digest(out/'program.ftlpu')),indent=2))
        graph=json.loads((out/'graph_plan.json').read_text())
        check_structure(out,graph)
        layouts=json.dumps(graph)+(out/'decoder_layer.schedule.mlir').read_text()
        assert 'distributed16' not in layouts and 'distributed_16' not in layouts
        lookup_index=[i for i,arg in enumerate(model.args) if arg.startswith('%lookup:')][0]
        bindings=[s for s in graph['input_sources'] if s['logical_argument']==lookup_index]
        assert len(bindings)==1 and bindings[0]['source_contiguous'] and bindings[0]['source_offset']==0
        lines=(out/'inputs.txt').read_text().splitlines();lines[bindings[0]['binding_index']]='@table:'+str(manifest_path.resolve())
        (out/'inputs.txt').write_text('\n'.join(lines)+'\n')
        record['status']='compiled_only'
        if a.prepare_only:return
        record['status']='running';(out/'summary.json').write_text(json.dumps(record,indent=2))
        if not a.verify_only:run([exe('runtime','compiled_stage_file_runner'),out/'program.ftlpu',out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        errors={};actuals={}
        for i,name in enumerate(names):
            shape=gold[name].shape;width=int(np.prod(shape[1:]))
            if name not in column_outputs:actual=read_bf16(out/f'actual.{i}.bin',shape)
            else:actual=np.fromfile(out/f'actual.{i}.bin','<f4').reshape(width,t).T.reshape(shape) if name=='engram_gate' else read_bf16(out/f'actual.{i}.bin',(width,t)).T.reshape(shape)
            errors[name]=metric(actual,gold[name])
            actuals[name]=actual
        record['metrics']=errors
        if decode:
            check_decode_outputs(actuals, gold, position, record)
        assert all(m['finite'] and m['relative_l2']<.01 and m['cosine']>.9999 for m in errors.values()),errors
        assert errors['engram_gate']['max_abs']<.002
        local={}
        for name,source,role,groups in [('q_a','attention_rmsnorm','attn_wq_a',1),
                ('kv_raw','attention_rmsnorm','attn_wkv',1),('q_b','q_norm','attn_wq_b',1),
                ('o_a','context_flat','attn_wo_a',8),('o_b','o_a','attn_wo_b',1)]:
            source_value=actuals[source];w,s=values[role],values[role+'_scale']
            reference=project_grouped_bf16_activation(source_value,w,s,groups) if groups>1 else project_bf16_activation(source_value,w,s)
            local[name]=metric(actuals[name],reference)
            assert np.array_equal(actuals[name].view('u4'),reference.view('u4')),(name,local[name])
        assert np.array_equal(actuals['engram_projection'].view('u4'),egref.view('u4'))
        post_reference=expand(actuals['o_b'],actuals['engram_out'],actuals['attn_post'],actuals['attn_comb'])
        local['attention_post']=metric(actuals['attention_residual'],post_reference)
        assert local['attention_post']['relative_l2']<.01 and local['attention_post']['cosine']>.9999
        record['local_metrics']=local
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs','--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        stats=dict(re.findall(r'(\w+)=(\d+)',(out/'execution.log').read_text().splitlines()[-1]));assert stats['host_operations']=='0'
        if decode:
            assert int(stats['table_input_rows']) == t*24,stats
        record.update(status='passed',runtime=stats,timing=trace_times(out/'runtime.pipeline.csv'))
    except Exception as error:record.update(status='failed',error=str(error));raise
    finally:(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
