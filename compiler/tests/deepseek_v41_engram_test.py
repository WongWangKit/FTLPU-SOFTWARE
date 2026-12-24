"""Independent Engram compute test; Python supplies logical tensors/reference only."""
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
from deepseek_v41_qkv_reference import project_bf16_activation
from import_hf_decoder_layer import bf16, read_bf16


def reference(x,key,value,qw,kw):
    # Explicit FP32 arithmetic and the official normalization axes.
    weight=qw.astype('f4')*kw.astype('f4')
    rx=1/np.sqrt(np.mean(x*x,axis=-1,dtype='f4')+np.float32(1e-20))
    rk=1/np.sqrt(np.mean(key*key,axis=-1,dtype='f4')+np.float32(1e-20))
    score=np.sum(x*weight[None,:,:]*key,axis=-1,dtype='f4')*rx*rk*np.float32(x.shape[-1]**-.5)
    root=np.copysign(np.sqrt(np.maximum(np.abs(score),np.float32(1e-6))),score)
    gate=(1/(1+np.exp(-root.astype('f8')))).astype('f4')
    return bf16(x+gate[:,:,None]*value[:,None,:]),gate,score


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('build-dir','target-config','output-dir'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--weights',type=Path)
    p.add_argument('--gate-only',action='store_true')
    p.add_argument('--gate-fixture',type=Path,help='Isolate the gate using prepared full-size reference K/V and real q/k weights')
    p.add_argument('--lookup-source',type=Path,help='Independent BF16 lookup reference for a new token fixture')
    p.add_argument('--table-manifest',type=Path,help='Use actual C2C row-table ingress instead of uploading gathered lookup data')
    p.add_argument('--decode-lookup-step', type=Path,
                   help='Use a verified B32 × T1 hash/lookup step for the independent Engram projection and gate')
    p.add_argument('--projection-vector-overlap',action='store_true',help='Enable compiler-proven MXM/independent VXM overlap')
    p.add_argument('--projection-page-statistics',action='store_true',help='Lower gate reductions on actual projection page domains')
    p.add_argument('--projection-consumer-overlap',action='store_true',help='Pipeline completed-page statistics with the next projection page')
    p.add_argument('--hidden',type=int,default=5120)
    p.add_argument('--tokens',type=int,default=32)
    p.add_argument('--seed',type=int,default=411117,help='Seed for the synthetic residual input')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--reuse-program',action='store_true',help='Reuse the compiled program only when kernel and target hashes match')
    p.add_argument('--verify-only',action='store_true',help='Validate existing runtime output; requires --reuse-program')
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    decode_step = None
    if a.decode_lookup_step:
        if a.lookup_source or a.table_manifest or a.gate_only or a.tokens!=32:
            p.error('--decode-lookup-step requires the full B32 compute path and supplies both lookup inputs')
        step_dir=a.decode_lookup_step.resolve()
        report=json.loads((step_dir.parent/'summary.json').read_text())
        decode_step=next((v for v in report['steps'] if step_dir.name==f"step{v['step']}"), None)
        if (report.get('status')!='passed' or report.get('batch')!=32 or report.get('q_len')!=1
                or not decode_step or decode_step['lookup_rows']!=32*24 or decode_step['matched_bytes']!=32*6144*2):
            p.error('Decode lookup step has not passed B32 × T1 indexed ingress verification')
        a.lookup_source=step_dir/'expected.bin'
        a.table_manifest=step_dir/'table.txt'
    if a.verify_only and not a.reuse_program:p.error('--verify-only requires --reuse-program')
    if a.gate_fixture and not a.gate_only:p.error('--gate-fixture requires --gate-only')
    if a.table_manifest and (not a.lookup_source or a.gate_only):p.error('--table-manifest requires full compute and --lookup-source')
    d,t=a.hidden,a.tokens
    assert d%32==0 and t%32==0 and d>0 and t>0
    rng=np.random.default_rng(a.seed)
    x=bf16(rng.normal(0,.3,(t,4,d)).astype('f4'))
    if a.gate_fixture:x=read_bf16(a.gate_fixture/'x.bin',(t,4,d))
    model=Model(out,quantize_activation=False);model.input('x',x)
    if a.gate_only:
        key=bf16(rng.normal(0,.4,(t,4,d)).astype('f4'));value=bf16(rng.normal(0,.2,(t,d)).astype('f4'))
        qw=bf16(rng.uniform(.6,1.3,(4,d)).astype('f4'));kw=bf16(rng.uniform(.6,1.3,(4,d)).astype('f4'))
        # Orthogonal dot -> exactly zero, both positive/negative correlated streams.
        x[0]=1;key[0,:,::2]=1;key[0,:,1::2]=-1;qw[:]=1;kw[:]=1
        key[1,0]=x[1,0];key[1,1]=-x[1,1]
        if a.gate_fixture:
            x=read_bf16(a.gate_fixture/'x.bin',(t,4,d))
            projected=np.load(a.gate_fixture/'projection.expected.npy')
            assert projected.shape==(t,5*d)
            key=projected[:,:4*d].reshape(t,4,d);value=projected[:,4*d:]
            qw=read_bf16(a.gate_fixture/'qw.bin',(4,d));kw=read_bf16(a.gate_fixture/'kw.bin',(4,d))
        # Rewrite the input after constructing edge cases.
        from import_hf_decoder_layer import bf16_bits
        bf16_bits(x).tofile(out/'x.bin')
        model.input('key',key);model.input('value',value)
        projection=None
    else:
        assert a.weights and d==5120 and t==32
        meta=json.loads((a.weights/'provenance.json').read_text())
        def read(name):
            e=meta['tensors'][name];path=a.weights/e['file'];raw=path.read_bytes()
            assert hashlib.sha256(raw).hexdigest()==e['sha256']
            if e['dtype']=='BF16':return read_bf16(path,e['shape'])
            return np.frombuffer(raw,dtype='u1').reshape(e['shape'])
        w,s=read('wkv'),read('wkv_scale');qw,kw=read('q_weight'),read('k_weight')
        if a.lookup_source:lookup=read_bf16(a.lookup_source,(t,6144))
        else:
            e=meta['lookup'];lookup=read_bf16(a.weights/e['file'],e['shape'])
            assert hashlib.sha256((a.weights/e['file']).read_bytes()).hexdigest()==e['sha256']
        model.input('lookup',lookup);model.input('wkv',w,'f8E4M3FN');model.input('wkv_scale',s,'f8E8M0FNU')
        projected=model.projection('projection','lookup','wkv','wkv_scale',t,5*d)
        # Logical slices only. C++ chooses physical address views and layouts.
        for name,width,start in [('key_flat',4*d,0),('value',d,4*d)]:
            indices=[row*5*d+start+col for row in range(t) for col in range(width)]
            model.op(name,'indexed_view',[projected],(t,width),
                'sources=array<i64:'+','.join('0' for _ in indices)+'>,indices=array<i64:'+','.join(map(str,indices))+'>',generic=True)
        model.reshape('key','key_flat',(t,4,d))
        projection=project_bf16_activation(lookup,w,s)
        key=projection[:,:4*d].reshape(t,4,d);value=projection[:,4*d:]
    model.input('qw',qw);model.input('kw',kw)
    gold,gg,score=reference(x,key,value,qw,kw)
    model.types['updated']=model.ty((t,4,d));model.types['gate']=model.ty((t,4),'f32')
    operands=['x','key','value','qw','kw']
    model.ops.append('%updated, %gate = "ftlpu.kernel.engram_gate"('+','.join('%'+n for n in operands)+') '
        '{epsilon=1.0e-20:f32,clamp_min=1.0e-6:f32,ftlpu.logical_name="engram_gate"} : ('+
        ','.join(model.types[n] for n in operands)+') -> ('+model.types['updated']+','+model.types['gate']+')')
    model.reshape('flat','updated',(t,4*d))
    model.op('columns','transpose',['flat'],(4*d,t),'permutation=array<i64:1,0>',generic=True)
    model.op('gate_columns','transpose',['gate'],(4,t),'permutation=array<i64:1,0>',dtype='f32',generic=True)
    outputs=['columns','gate_columns']
    if projection is not None:outputs+=['projection']
    model.write(outputs)
    kernel=out/'kernel.mlir';kernel.write_text(kernel.read_text().replace('module attributes {','module attributes {ftlpu.native_output_pieces=true,',1))
    if a.projection_vector_overlap:
        kernel.write_text(kernel.read_text().replace('module attributes {','module attributes {ftlpu.projection_vector_overlap=true,',1))
    if a.projection_page_statistics or a.projection_consumer_overlap:
        kernel.write_text(kernel.read_text().replace('module attributes {','module attributes {ftlpu.projection_page_statistics=true,',1))
    if a.projection_consumer_overlap:
        kernel.write_text(kernel.read_text().replace('module attributes {','module attributes {ftlpu.projection_consumer_overlap=true,',1))
    record=dict(status='preparing',scope='Engram gate only, synthetic operands' if a.gate_only else 'Engram compute only with real table rows and weights; no device tokenizer/hash/lookup',
        input_shape=list(x.shape),persistent_state=None,raw_macro=True,device_lookup=False,
        projection_vector_overlap=a.projection_vector_overlap,
        projection_page_statistics=a.projection_page_statistics or a.projection_consumer_overlap,
        projection_consumer_overlap=a.projection_consumer_overlap,
        limits=dict(relative_l2=.01,cosine=.9999,gate_max_abs=.002),
        precision='BF16 X/K/V/q_weight/k_weight and final output; FP32 intermediates; existing special-ALU LUT precision',
        score_range=[float(score.min()),float(score.max())],command=[sys.executable,*sys.argv])
    if a.gate_fixture:record['scope']='Isolated gate with reference projection K/V, real q/k weights and synthetic residual X'
    if a.table_manifest:
        record.update(scope='Host hash + C2C BF16 row lookup + device Engram projection/gate/residual; synthetic residual X',
            device_lookup=True,table_format='offline FP8-to-BF16 byte-planar table',host_hash=True,
            table_manifest=str(a.table_manifest.resolve()))
    if decode_step:
        record.update(batch=t,q_len=1,decode_step=decode_step['step'],initial_positions=report['initial_positions'],
                      scope='B32 single-token Engram: indexed C2C BF16 embeddings, FP8 Wkv, four gates and residuals',
                      lookup_evidence=str(step_dir.parent/'summary.json'),
                      persistent_state='The per-request hash histories are validated in the lookup fixture',
                      synthetic_input='32 independent BF16 four-stream residuals')
    np.save(out/'expected.npy',gold);np.save(out/'gate.expected.npy',gg)
    if projection is not None:np.save(out/'projection.expected.npy',projection)
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture(a.target_config),FTLPU_GRAPH_PROGRESS='1',FTLPU_SESSION_PROGRESS='1')
    exe=lambda folder,name:a.build_dir.resolve()/folder/(name+'.exe')
    try:
        manifest=out/'compile_manifest.json'
        fingerprint={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (kernel,a.target_config,exe('compiler','ftlpu-compile'))}
        if a.reuse_program:
            assert json.loads(manifest.read_text())==fingerprint,'Prepared program source/target/compiler mismatch'
        else:
            run([exe('compiler','ftlpu-compile'),'--input',kernel,'--input-stage','kernel','--target-config',a.target_config.resolve(),
                 '--icu-compression','raw-macro','--output',out/'program.ftlpu'],out/'compile.log',env)
            manifest.write_text(json.dumps(fingerprint,indent=2))
        if a.table_manifest:
            sources=json.loads((out/'graph_plan.json').read_text())['input_sources']
            bindings=[s for s in sources if s['logical_argument']==1]
            assert len(bindings)==1 and bindings[0]['source_contiguous'] and bindings[0]['source_offset']==0 and bindings[0]['shape']==[t,6144],bindings
            lines=(out/'inputs.txt').read_text().splitlines()
            lines[bindings[0]['binding_index']]='@table:'+str(a.table_manifest.resolve())
            (out/'inputs.txt').write_text('\n'.join(lines)+'\n')
        if a.projection_consumer_overlap:
            structure=json.loads((out/'graph_plan.json').read_text())
            groups=structure['projection_vector_overlap']
            assert groups and all(g['status']=='enabled' for g in groups),groups
            path=json.loads((out/'lowering_path.json').read_text())
            assert not path['projection_vector_fallback'],path
            record['page_pipeline_groups']=len(groups)
            record['projection_input_reused_pages']=sum(n.get('projection_input_reused',False) for n in structure['nodes'])
        record['status']='compiled_only'
        if a.prepare_only:return
        record['status']='verifying' if a.verify_only else 'running'
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        if not a.verify_only:
            run([exe('runtime','compiled_stage_file_runner'),out/'program.ftlpu',out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs','--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        actual=read_bf16(out/'actual.0.bin',(4*d,t)).T.reshape(x.shape)
        gate=np.fromfile(out/'actual.1.bin',dtype='<f4').reshape(4,t).T
        metrics=dict(updated=metric(actual,gold),gate=metric(gate,gg))
        record['metrics']=metrics
        assert metrics['updated']['finite'] and metrics['updated']['relative_l2']<.01 and metrics['updated']['cosine']>.9999,metrics
        assert metrics['gate']['finite'] and metrics['gate']['max_abs']<.002,metrics
        if decode_step:
            requests=[metric(row,ref) for row,ref in zip(actual,gold)]
            assert all(m['finite'] and m['relative_l2']<.01 and m['cosine']>.9999 for m in requests)
            record['request_residual']=requests
        if projection is not None:
            got=read_bf16(out/'actual.2.bin',projection.shape);metrics['projection']=metric(got,projection)
            assert np.array_equal(got,projection),metrics['projection']
        stats=dict(re.findall(r'(\w+)=(\d+)',(out/'execution.log').read_text().splitlines()[-1]))
        assert stats['host_operations']=='0'
        if a.table_manifest:assert int(stats['table_input_rows'])==t*24 and int(stats['table_input_physical_bytes'])>0
        plan=(out/'graph_plan.json').read_text();assert 'distributed16' not in plan
        structure=json.loads(plan)
        native=[p for node in structure['nodes'] for p in node.get('native_projections',[])]
        if projection is not None:
            assert sum(p['n'] for p in native)==5*d and all(p['k']==6144 and p['m']==t for p in native)
        record.update(status='passed',metrics=metrics,runtime=stats,timing=trace_times(out/'runtime.pipeline.csv'),
            structure=dict(nodes=len(structure['nodes']),native_projection_pages=len(native),output_archive_copies=structure.get('native_output_archive_copies')),
            executable_sha256={name:hashlib.sha256(exe(folder,name).read_bytes()).hexdigest() for folder,name in [('compiler','ftlpu-compile'),('runtime','compiled_stage_file_runner'),('runtime','ftlpu_icu_program_export')]},
            runtime_pipeline=str(out/'runtime.pipeline.csv'),runtime_icu_index=str(out/'runtime_icu_programs/index.csv'))
    except Exception as exc:record.update(status='failed',error=str(exc));raise
    finally:(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
