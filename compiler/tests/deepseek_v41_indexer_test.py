"""Indexer scoring and position TopK through C++ lowering and actual raw macros."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from runpy import run_path
import re
import sys
import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_qkv_norm_test import run,trace_times
from deepseek_v41_mhc_test import metric
from deepseek_v41_qkv_reference import tensor,project_bf16_activation,norm,REVISION
from import_hf_decoder_layer import bf16,read_bf16
from import_deepseek_v41_indexer import SPECS


def recorded_index_layer(run,summary):
    if 'layer' in summary:
        return summary['layer']
    command=summary['command']
    parameters=Path(command[command.index('--weights')+1])
    if not parameters.is_absolute():
        parameters=Path(__file__).resolve().parents[2]/parameters
    provenance=json.loads((parameters/'provenance.json').read_text())
    assert provenance['revision']==summary['revision']==REVISION
    for role,item in provenance['tensors'].items():
        assert hashlib.sha256((run/(role+'.bin')).read_bytes()).hexdigest()==item['sha256']
    return provenance['layer']


def task_execution(out, record, exporter, env):
    """Export the linked image of each invocation, using only observed counters."""
    completed = re.findall(r'^completed task (\d+) (.*)$', (out/'execution.log').read_text(),
                           flags=re.MULTILINE)
    if [int(i) for i, _ in completed] != list(range(len(record['tasks']))) or not completed:
        raise ValueError('Completed device tasks do not match the package manifest')
    intervals = {}
    with (out/'runtime.pipeline.csv').open(encoding='utf-8-sig', newline='') as src:
        for row in csv.DictReader(src):
            if row['resource'] != 'Session.Invocation':
                continue
            index = int(re.search(r'\bindex=(\d+)', row['detail'])[1])
            if index in intervals or int(row['inner_count'])*int(row['outer_count']) != 1:
                raise ValueError('Expected one runtime interval per invocation')
            intervals[index] = [int(row['start']), int(row['end'])]
    invocations = [intervals[i] for i in range(len(completed))]
    assert len(invocations) == len(intervals) and all(a < b for a,b in invocations)
    assert all(left[1] <= right[0] for left,right in zip(invocations,invocations[1:]))
    record['task_runtime'] = []
    for i, (_, line) in enumerate(completed):
        counters = dict(re.findall(r'(\w+)=(\d+)', line))
        assert counters['host_operations'] == counters['device_copies'] == '0'
        assert i == len(completed)-1 or counters['host_downloads'] == '0'
        task = out / f'task{i}'
        image = task/'actual.runtime.ftlpu'
        run([exporter, image, task/'runtime_icu_programs', '--pre-execution-dir',
             task/'actual.pre_execution', '--compute-imem-segments'], task/'export.log', env)
        record['task_runtime'].append(dict(task=i, invocation=invocations[i], cumulative=counters,
            image=str(image.relative_to(out)), sha256=hashlib.sha256(image.read_bytes()).hexdigest()))
    timing = trace_times(out/'runtime.pipeline.csv')
    duration = sum(stop-start for start,stop in invocations)
    timing.update(invocations=invocations, invocation_cycles=duration,
                  between_tasks=invocations[-1][1]-invocations[0][0]-duration)
    tools = Path(__file__).resolve().parents[2]/'tools'
    measures = run_path(str(tools/'lpu32_trace_utilization.py'))
    target = json.loads((out/'target_config.json').read_text())
    units = target['throughput']['mxms_per_hemisphere']
    slots = target['vxm']['alus']
    if 'logical_macs_by_op' in record:
        lanes = target['topology']['tiles_per_slice'] * target['topology']['lanes_per_tile']
        usage = measures['measure_model_compute'](out, invocations[-1][1], units, lanes*lanes,
                                                  record['logical_macs_by_op'], vxm_slots=slots)
        for window in (usage['input_to_output_ready'],usage['compute_window']):
            window['effective_mac'] = usage['logical_macs'] / (usage['mxm_count']*lanes*lanes*window['cycles'])
    else:
        usage = measures['measure_trace'](out, invocations[-1][1], mxms_per_hemisphere=units, vxm_slots=slots)
        usage.update(mxm_count=2*units, vxm_control_slots=slots)
    assert duration == usage['compute_window']['invocation_cycles']
    timing['idle_page_wait_cycles'] = usage['compute_window']['idle_page_wait_cycles']
    record.update(runtime=counters, timing=timing, utilization=usage)
    (out/'fu_utilization.json').write_text(json.dumps(usage, indent=2)+'\n')


def execute(a,model,outputs,gold,dtypes,scope,extra=None,export_columns=True,column_outputs=()):
    out=model.folder;diagnostic=[];column_exports={}
    (out/'fu_utilization.json').unlink(missing_ok=True)
    # Semantic output views only; C++ determines whether transport is needed.
    for n in outputs:
        value=n;shape=gold[n].shape
        if len(shape)>2:value=model.op(n+'_flat','reshape',[value],(shape[0],int(np.prod(shape[1:]))),dtype=dtypes[n])
        # Native position TopK carries queries in lanes. Read those columns
        # directly, including short groups, without a packed SXM transpose.
        # Keep the original diagnostic order for other ragged outputs.
        topk_columns=(getattr(a,'resident_vxm',False) and getattr(a,'stage',None)=='topk'
                      and n=='indices' and shape[0]>1)
        column_exports[n]=topk_columns or ((export_columns or n in column_outputs) and shape[0]%32==0)
        diagnostic.append(model.op(n+'_columns','transpose',[value],(int(np.prod(shape[1:])),shape[0]),
            'permutation=array<i64:1,0>',dtype=dtypes[n],generic=True) if column_exports[n] else value)
    device_tasks = getattr(a,'device_tasks',False)
    if device_tasks and (getattr(a,'schedule_backend_dir',None) or getattr(a,'plan_compiler_dir',None)):
        raise ValueError('--device-tasks requires a single compiler and runtime build')
    kernel=out/'kernel.mlir'
    if device_tasks or getattr(a,'resident_vxm',False):
        model.write(diagnostic,vxm_output_each=True,vxm_rne_boundaries=True,native_output_pieces=True)
    else:
        model.write(diagnostic)
        kernel.write_text(kernel.read_text().replace('module attributes {','module attributes {ftlpu.native_output_pieces=true,',1))
    cfg=a.target_config.read_bytes();(out/'target_config.json').write_bytes(cfg)
    record=dict(status='preparing',scope=scope,revision=REVISION,raw_macro=True,outputs=outputs,
        command=[sys.executable,*sys.argv],external_memory=json.loads(cfg)['external_memory'])
    if extra:record.update(extra)
    for n in outputs:np.save(out/(n+'.expected.npy'),gold[n])
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    # The compiled target selects MEM or FIFO. Both "wide" and "fifo"
    # override that selection, even for an ordinary MEM-buffered build.
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_GRAPH_PROGRESS='1',FTLPU_SESSION_PROGRESS='1')
    # Optional two-stage replay keeps the Schedule emitted by the compiler
    # under test and uses one matched Command encoder / CModel / ICU exporter.
    backend=getattr(a,'schedule_backend_dir',None)
    def tool(root, area, name):
        return root.resolve()/area/(name+('.exe' if os.name=='nt' else ''))
    def exe(area,name):
        return tool(backend if backend and area=='runtime' else a.build_dir,area,name)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    try:
        record['status']='compiling'
        (out/'summary.json').write_text(json.dumps(record,indent=2))
        paging=['--projection-paging',a.projection_paging] if getattr(a,'projection_paging','capacity')!='capacity' else []
        plan_build=getattr(a,'plan_compiler_dir',None)
        if plan_build:
            planner=tool(plan_build,'compiler','ftlpu-compile')
            plan_ir=out/'plan.mlir'
            run([planner,'--input',kernel,'--input-stage','kernel','--target-config',out/'target_config.json',
                 *paging,'--icu-compression','raw-macro','--emit-plan','--output',plan_ir],out/'emit_plan.log',env)
            record['plan_replay']=dict(compiler=str(planner),compiler_sha256=sha(planner),plan_sha256=sha(plan_ir))
            paging.extend(['--input-plan',plan_ir])
        frontend=out/('frontend.ftlpu' if backend else 'program.ftlpu')
        if device_tasks:
            record['device_tasks']=True
            frontend=out/'manifest.json'
            paging.extend(['--emit-device-tasks','--device-task-inputs',out/'inputs.txt'])
        run([exe('compiler','ftlpu-compile'),'--input',kernel,'--input-stage','kernel','--target-config',out/'target_config.json',*paging,
             '--icu-compression','raw-macro','--output',frontend],out/'compile.log',env)
        if plan_build:
            assert sha(plan_ir)==record['plan_replay']['plan_sha256']
        if backend:
            schedule=out/'decoder_layer.schedule.mlir'
            encoder=tool(backend,'compiler','ftlpu-compile')
            record['schedule_replay']=dict(compiler=str(encoder),compiler_sha256=sha(encoder),
                                           schedule_sha256=sha(schedule),frontend_sha256=sha(frontend))
            run([encoder,'--input',schedule,'--input-stage','schedule','--target-config',out/'target_config.json',
                 '--icu-compression','raw-macro','--output',out/'program.ftlpu'],out/'schedule_encode.log',env)
            assert sha(schedule)==record['schedule_replay']['schedule_sha256']
        plan_text=(out/'graph_plan.json').read_text()
        assert all(name not in plan_text for name in ('distributed16','distributed_16'))
        plan=json.loads(plan_text)
        record['structure']=dict(nodes=len(plan['nodes']),native_output_archive_copies=plan['native_output_archive_copies'],
            linker_transport_vectors=sum(t['vectors'] for t in plan['linker_mem_transports']))
        runner=exe('runtime','resident_stage_pair_runner' if device_tasks else 'compiled_stage_file_runner')
        program=out/('model.ftlpum' if device_tasks else 'program.ftlpu')
        if device_tasks:
            record['tasks']=json.loads(frontend.read_text())
        record['signatures']={n:sha(p) for n,p in dict(compiler=exe('compiler','ftlpu-compile'),runner=runner,
            target=out/'target_config.json',kernel=kernel,program=program).items()}
        record['status']='executing';(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        if device_tasks:
            run([runner,'--package',program,out/'inputs.txt',out],out/'execution.log',env)
            task_execution(out,record,exe('runtime','ftlpu_icu_program_export'),env)
        else:
            run([runner,program,out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
            run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
                 '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
            execution=(out/'execution.log').read_text()
            stats=dict(re.findall(r'(\w+)=(\d+)',execution.splitlines()[-1]))
            assert stats['host_operations']=='0'
            if getattr(a,'resident_vxm',False):
                expected=json.loads(cfg).get('sxm',{}).get('transpose_architecture','mem-buffered')
                if expected=='wide':
                    expected='fifo'
                assert 'sxm_architecture='+expected in execution.split(), 'SXM build and requested hardware differ'
                assert b'NVX1' in program.read_bytes(), 'missing native VXM image'
                record['sxm_architecture']=expected
            record.update(runtime=stats,timing=trace_times(out/'runtime.pipeline.csv'))
        if 'weight_page_runtime_wait_cycles' in record['runtime']:
            record['timing']['weight_page_runtime_wait_cycles']=int(record['runtime']['weight_page_runtime_wait_cycles'])
        actual={}
        for i,n in enumerate(outputs):
            shape=gold[n].shape;path=out/(f'output{i}.bin' if device_tasks else f'actual.{i}.bin')
            stored=(int(np.prod(shape[1:])),shape[0]) if column_exports[n] else (shape[0],int(np.prod(shape[1:])))
            flat=read_bf16(path,stored) if dtypes[n]=='bf16' else np.fromfile(path,'<f4').reshape(stored)
            actual[n]=(flat.T if column_exports[n] else flat).reshape(shape);np.save(out/('actual.'+n+'.npy'),actual[n])
        record.update(metrics={n:metric(actual[n],gold[n]) for n in outputs})
        record['status']='executed_pending_checks'
        return record,actual
    except Exception as e:
        record.update(status='failed',error=str(e));raise
    finally:(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')


def rotary(x,positions,rd=64,theta=10000.,original=0,factor=1.,beta_fast=32.,beta_slow=1.):
    f=1/np.power(np.float32(theta),np.arange(0,rd,2,dtype='f4')/rd)
    if original:
        low=max(np.floor(rd*np.log(original/(beta_fast*2*np.pi))/(2*np.log(theta))),0)
        high=min(np.ceil(rd*np.log(original/(beta_slow*2*np.pi))/(2*np.log(theta))),rd-1)
        ramp=np.clip((np.arange(rd//2,dtype='f4')-np.float32(low))/np.float32(max(high-low,1e-3)),0,1)
        f=f/np.float32(factor)*ramp+f*(1-ramp)
    angles=np.asarray(positions,dtype='f4')[:,None]*f[None,:]
    shape=(len(x),)+(1,)*(x.ndim-2)+(rd//2,)
    c=np.cos(angles).reshape(shape);s=np.sin(angles).reshape(shape);out=x.copy()
    lo=x[...,-rd::2];hi=x[...,-rd+1::2]
    out[...,-rd::2]=bf16(lo*c-hi*s);out[...,-rd+1::2]=bf16(hi*c+lo*s)
    return out


def fp4_qdq(x):
    blocks=x.astype('f4').reshape(-1,32)
    amax=np.maximum(np.max(abs(blocks),axis=-1,keepdims=True),np.float32(6*2**-126))
    scale=np.exp2(np.ceil(np.log2(amax*np.float32(1/6)))).astype('f4')
    v=blocks/scale;levels=np.array([0,.5,1,1.5,2,3,4,6],dtype='f4')
    distance=abs(abs(v)[...,None]-levels)
    index=distance.argmin(-1)
    # Exact halfway cases use the even E2M1 significand code.
    right=np.minimum(index+1,7)
    tie=np.take_along_axis(distance,index[...,None],-1)[...,0]==np.take_along_axis(distance,right[...,None],-1)[...,0]
    index=np.where(tie & (index%2==1),right,index)
    return bf16(np.copysign(levels[index],v)*scale).reshape(x.shape)


def score_reference(q,k,w):
    dot=bf16(np.einsum('thd,cd->thc',q,k,optimize=True))
    weights=bf16(w*np.float32((q.shape[1]*q.shape[2])**-.5))
    products=bf16(np.maximum(dot,0)*weights[:,:,None])
    return bf16(products.sum(axis=1,dtype='f4'))


def topk_reference(scores,k,position,ratio,offset):
    t,c=scores.shape;keep=min(k,c);result=np.full((t,keep),-1,dtype='f4')
    for row in range(t):
        visible=min(c,(position+row+1)//ratio)
        ids=np.arange(visible);selected=np.lexsort((ids,-scores[row,:visible]))[:keep]
        selected=np.sort(selected);result[row,:len(selected)]=selected+offset
    return result


def check_topk(actual,scores,k,position,ratio,offset):
    assert np.isfinite(actual).all() and np.array_equal(actual,np.rint(actual))
    for row in range(len(scores)):
        visible=min(scores.shape[1],(position+row+1)//ratio);count=min(k,visible)
        valid=actual[row,:count].astype('i8')-offset
        assert np.all(actual[row,count:]==-1),(row,'unreachable output')
        assert np.all((valid>=0)&(valid<visible)) and len(np.unique(valid))==count
        assert np.all(valid[:-1]<valid[1:]),(row,'position order')
        if count:
            cutoff=np.sort(scores[row,:visible])[-count]
            assert np.all(scores[row,valid]>=cutoff),(row,'wrong topk score')
            mandatory=np.flatnonzero(scores[row,:visible]>cutoff)
            assert set(mandatory).issubset(set(valid)),(row,'missed strict winner')
    return dict(passed=True,exact_integer_indices=True,ties='any boundary tie allowed; strict winners and positions checked')


def topk_op(model,name,source,t,c,k,position,ratio=2,offset=0):
    return model.op(name,'position_topk',[source],(t,min(c,k)),
        f'k={k}:i64,query_position={position}:i64,compress_ratio={ratio}:i64,offset={offset}:i64',dtype='f32',generic=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device-tasks',action='store_true',help='Execute a native resident task package')
    p.add_argument('--resident-vxm',action='store_true',help='Lower vector operations to native VXM frames')
    for name in ('build-dir','target-config','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--stage',choices=('full','scores','topk'),default='full')
    p.add_argument('--weights',type=Path);p.add_argument('--compressor',type=Path)
    p.add_argument('--shared-indexer',type=Path,help='Prior device run that owns the index K cache for a reindex layer')
    p.add_argument('--normalized-input',type=Path,help='Local attention RMSNorm output for a reindex layer')
    p.add_argument('--previous-indexer',type=Path,help='Passed owner prefill K cache for a following owner decode step')
    p.add_argument('--tokens',type=int,default=32);p.add_argument('--candidates',type=int,default=17)
    p.add_argument('--topk',type=int,default=8);p.add_argument('--position',type=int,default=0)
    p.add_argument('--topk-cutoff-ties',action='store_true',
                   help='Test the first overflow with tied minima and mixed causal visibility')
    p.add_argument('--topk-normal-ties',action='store_true',
                   help='Separate control with the same ties and normal FP32 minima, not subnormals')
    p.add_argument('--topk-ratio',choices=(1,2),type=int,default=2,
        help='Token-to-global-position ratio of the standalone TopK input')
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    model=Model(out,quantize_activation=False);rng=np.random.default_rng(411118)
    limits=dict(relative_l2=.02,cosine=.9998,local_scores_relative_l2=.005)
    record=None
    try:
        if a.stage=='topk':
            t,c=a.tokens,a.candidates;scores=rng.normal(size=(t,c)).astype('f4')
            scores[:,::5]=0
            if c>4:scores[:,1]=np.nextafter(np.float32(0),np.float32(1));scores[:,2]=-scores[:,1]
            if a.topk_normal_ties and a.topk_cutoff_ties:
                p.error('Choose only one tied-minimum fixture')
            if a.topk_cutoff_ties or a.topk_normal_ties:
                assert c==a.topk+1 and t>=4 and c>=4
                scores.fill(0.)
                gap=np.float32(1) if a.topk_normal_ties else np.nextafter(np.float32(0),np.float32(1))
                for row in range(t):
                    tied={0:(0,c-1),1:(0,1),2:(c//2,c//2+1),3:(c-1,c-1)}[row%4]
                    scores[row,list(tied)]=-gap
            model.input('scores',scores,'f32');topk_op(model,'indices','scores',t,c,a.topk,a.position,a.topk_ratio,offset=128)
            gold={'indices':topk_reference(scores,a.topk,a.position,a.topk_ratio,128)}
            record,actual=execute(a,model,['indices'],gold,{'indices':'f32'},'finite-score causal position TopK kernel',
                dict(tokens=t,candidates=c,k=a.topk,position=a.position,compress_ratio=a.topk_ratio,score_dependent_selection=c>a.topk))
            record['selection']=check_topk(actual['indices'],scores,a.topk,a.position,a.topk_ratio,128)
            if a.topk_cutoff_ties or a.topk_normal_ties:
                np.testing.assert_array_equal(actual['indices'],gold['indices'])
                record['cutoff_tie_fixture']='normal' if a.topk_normal_ties else 'subnormal'
                record['cutoff_ties_match_position_order']=True
        elif a.stage=='scores':
            t,c=a.tokens,a.candidates
            q=bf16(rng.normal(size=(t,32,128)).astype('f4')*.2)
            k=bf16(rng.normal(size=(c,128)).astype('f4')*.2)
            w=bf16(rng.normal(size=(t,32)).astype('f4'))
            for n,v in [('q',q),('k',k),('w',w)]:model.input(n,v)
            model.op('scores','indexer_scores',['q','k','w'],(t,c),generic=True)
            gold={'scores':score_reference(q,k,w)}
            record,actual=execute(a,model,['scores'],gold,{'scores':'bf16'},'Indexer scoring core; synthetic Q/K/weights',dict(limits=limits))
            m=record['metrics']['scores'];assert m['finite'] and m['relative_l2']<limits['local_scores_relative_l2'],m
        else:
            assert a.weights and bool(a.compressor)!=bool(a.shared_indexer)
            source=a.compressor or a.shared_indexer
            prev=json.loads((source/'summary.json').read_text());assert prev['status']=='passed' and prev['revision']==REVISION
            t=prev['tokens'];position=prev.get('start_pos',prev.get('position',0))
            assert (t>0 and position==0) or (t==1 and position>0)
            meta=json.loads((a.weights/'provenance.json').read_text());assert meta['revision']==REVISION
            config_path=Path(__file__).resolve().parents[2]/'results/deepseek_v41_flash_assessment/official_config.json'
            from import_deepseek_v41_layer0_qkv import CONFIG_SHA
            assert hashlib.sha256(config_path.read_bytes()).hexdigest()==CONFIG_SHA
            config=json.loads(config_path.read_text())['text_config'];yarn=config['rope_scaling']
            layer=meta['layer'];assert layer in config['index_source_layer_ids']
            owner=max(l for l in config['kv_source_layer_ids'] if l<=layer)
            source_layer=prev['layer'] if a.compressor else recorded_index_layer(source,prev)
            assert source_layer==owner and bool(a.compressor)==(owner==layer)
            ratio=config['compress_ratios'][layer];c=(position+t)//ratio
            if c<1:raise ValueError('This scoring test requires at least one completed compression group')
            new_rows=c-position//ratio
            offset=t if position==0 else config.get('sliding_window',config.get('window_size'))
            if a.compressor:
                x=read_bf16(source/'x.bin',(t,5120))
                if new_rows:
                    key_input=source/'actual.latent.npy'
                    latent=np.load(key_input);assert latent.shape==(new_rows,512)
                if position:
                    assert a.previous_indexer and ratio in (1,2)
                    prior=json.loads((a.previous_indexer/'summary.json').read_text())
                    assert prior['status']=='passed' and prior['layer']==layer and prior['revision']==REVISION
                    assert prior['position']+prior['tokens']==position
                    assert prior['signatures']['target']==hashlib.sha256(a.target_config.read_bytes()).hexdigest()
                    if 'weight_manifest' in prior:
                        assert prior['weight_manifest']==hashlib.sha256((a.weights/'provenance.json').read_bytes()).hexdigest()
                    prior_key_file=a.previous_indexer/'actual.k.npy'
                    old_key=np.load(prior_key_file);assert old_key.shape==(c-new_rows,128)
                    if not new_rows:
                        key_input=prior_key_file
                        k_ref=old_key
                else:assert not a.previous_indexer
            else:
                assert prev.get('compress_ratio',config['compress_ratios'][source_layer])==ratio
                assert (c+config['candidate_block_size']-1)//config['candidate_block_size']<=config['candidate_topk_blocks']
                if a.normalized_input:
                    x=np.load(a.normalized_input,allow_pickle=False)
                    assert x.shape==(t,5120) and x.dtype==np.float32 and np.isfinite(x).all()
                    np.testing.assert_array_equal(x.view('u4'),bf16(x).view('u4'))
                else:
                    x=bf16(np.random.default_rng(41200+layer).normal(0,.2,(position+t,5120)).astype('f4'))[position:]
                key_input=source/'actual.k.npy';k_ref=np.load(key_input)
                assert k_ref.shape==(c,128)
            rope_options=dict(theta=config['compress_rope_theta'],original=yarn['original_max_position_embeddings'],
                factor=yarn['factor'],beta_fast=yarn['beta_fast'],beta_slow=yarn['beta_slow'])
            rope_attrs=f'theta={float(rope_options["theta"]):.9e}:f32,yarn_original_length={rope_options["original"]}:i64,'+\
                f'yarn_factor={float(rope_options["factor"]):.9e}:f32,yarn_beta_fast={float(rope_options["beta_fast"]):.9e}:f32,yarn_beta_slow={float(rope_options["beta_slow"]):.9e}:f32'
            specs={n:s for n,s in SPECS.items() if (a.compressor and new_rows) or n not in ('wk','k_norm')}
            assert all(meta['tensors'][n]['name']==f'layers.{layer}.attn.'+s[0] for n,s in specs.items())
            weights={n:tensor(a.weights,meta,n,dtype,tuple(shape)) for n,(_,dtype,shape) in specs.items()}
            model.input('x',x)
            if a.compressor and new_rows:model.input('latent',latent)
            else:model.input('k',k_ref)
            for n,(_,dtype,_) in specs.items():model.input(n,weights[n],{'BF16':'bf16','F8_E4M3':'f8E4M3FN','F8_E8M0':'f8E8M0FNU'}[dtype])
            qa=model.projection('qa','x','wq_a','wq_a_scale',t,1280)
            qr=model.op('qr','rms_norm',[qa,'q_norm'],(t,1280),'axis=1:i64,epsilon=1.000000e-20:f32')
            qb=model.projection('qb',qr,'wq_b','wq_b_scale',t,4096)
            qh=model.reshape('qh',qb,(t,32,128))
            q=model.op('q','rope',[qh],(t,32,128),f'heads=32:i64,head_dim=128:i64,rotary_dim=64:i64,rotary_offset=64:i64,interleaved=true,position_offset={position}:i64,'+rope_attrs)
            def projection(n,source,weight,m,k,width):
                wt=model.op(n+'_wt','transpose',[weight],(k,width),'permutation=array<i64:1,0>',generic=True)
                return model.op(n,'matmul',[source,wt],(m,width),f'm={m}:i64,n={width}:i64,k={k}:i64,unit="MXM",rhs_scale=1.0:f32,mxm_precision="bf16"',generic=True)
            k='k'
            if a.compressor and new_rows:
                first_key=(c-new_rows)*ratio
                wk=projection('k_raw','latent','wk',new_rows,512,128)
                kn=model.op('kn','rms_norm',[wk,'k_norm'],(new_rows,128),'axis=1:i64,epsilon=1.000000e-20:f32')
                kh=model.reshape('kh',kn,(new_rows,1,128))
                kr=model.op('k_rope','rope',[kh],(new_rows,1,128),f'heads=1:i64,head_dim=128:i64,rotary_dim=64:i64,rotary_offset=64:i64,interleaved=true,position_stride={ratio}:i64,position_offset={first_key}:i64,'+rope_attrs)
                k=model.reshape('k_new' if position else 'k',kr,(new_rows,128))
                k_ref=rotary(norm(bf16(latent@weights['wk'].T),weights['k_norm'],1e-20),first_key+np.arange(new_rows)*ratio,**rope_options)
                if position:
                    model.input('prior_k_cache',np.concatenate([old_key,np.zeros((new_rows,128),'f4')]))
                    k=model.op('k','update_rows',['prior_k_cache',k],(c,128),f'offset={c-new_rows}:i64',generic=True)
                    k_ref=np.concatenate([old_key,k_ref])
            w=projection('w','x','weights_proj',t,5120,32)
            model.op('scores','indexer_scores',[q,k,w],(t,c),generic=True)
            publishes_blocks=layer==config['candidate_source_layer_id']
            if publishes_blocks:
                width=config['candidate_block_size'];block_keep=config['candidate_topk_blocks']
                assert ratio==1
                score_fp32=model.op('candidate_scores','vector_alu',['scores','scores'],(t,c),
                    'kind="multiply",use_immediate=true,immediate=1.0:f32,reduce=false,ftlpu.vector_require_fp32',dtype='f32')
                model.op('candidate_blocks','candidate_block_mask',[score_fp32],(t,(c+width-1)//width),
                         f'block_size={width}:i64,keep_blocks={block_keep}:i64,query_position={position}:i64',dtype='f32',generic=True)
            topk_op(model,'indices','scores',t,c,512,position,ratio,offset=offset)
            qr_ref=norm(project_bf16_activation(x,weights['wq_a'],weights['wq_a_scale']),weights['q_norm'],1e-20)
            q_ref=rotary(project_bf16_activation(qr_ref,weights['wq_b'],weights['wq_b_scale']).reshape(t,32,128),position+np.arange(t),**rope_options)
            w_ref=bf16(x@weights['weights_proj'].T);s_ref=score_reference(q_ref,k_ref,w_ref)
            gold=dict(q=q_ref,k=k_ref,w=w_ref,scores=s_ref,indices=topk_reference(s_ref,512,position,ratio,offset))
            if a.shared_indexer:del gold['k']
            if publishes_blocks:
                from deepseek_v41_candidate_blocks_test import reference as candidate_reference
                gold['candidate_blocks']=candidate_reference(s_ref,width,block_keep,position)
            record,actual=execute(a,model,list(gold),gold,{n:'f32' if n in ('indices','candidate_blocks') else 'bf16' for n in gold},
                f'layer{layer} Indexer scoring and position selection; excludes long-context block pruning, attention and FFN',
                dict(layer=layer,compress_ratio=ratio,tokens=t,candidates=c,k=512,position=position,offset=offset,rope=rope_options,limits=limits,
                weight_manifest=hashlib.sha256((a.weights/'provenance.json').read_bytes()).hexdigest(),
                precision='Official FP8 projection weights dequantized in MXM; BF16 activations and Q/K (no FP4 QDQ); official BF16 dot/product/score boundaries, FP32 accumulation; exact FP32 diagnostic indices',
                key_source=str(key_input),key_owner=owner,key_input_sha256=hashlib.sha256(key_input.read_bytes()).hexdigest()),
                export_columns=not position)
            for n in (n for n in gold if n!='indices'):
                m=record['metrics'][n];assert m['finite'] and m['relative_l2']<limits['relative_l2'] and m['cosine']>limits['cosine'],(n,m)
            actual_key=actual.get('k',k_ref)
            local=score_reference(actual['q'],actual_key,actual['w'])
            record['local_scores']=metric(actual['scores'],local)
            assert record['local_scores']['relative_l2']<limits['local_scores_relative_l2']
            record['selection']=check_topk(actual['indices'],actual['scores'],512,position,ratio,offset)
            if publishes_blocks:
                np.testing.assert_array_equal(actual['candidate_blocks'],candidate_reference(actual['scores'],width,block_keep,position))
                record['candidate_source']=dict(storage='one indicator per block',width=width,keep=block_keep,
                    causal_mask_exact=True,block_eviction_required=(c+width-1)//width>block_keep)
            elif a.shared_indexer and (source/'actual.candidate_blocks.npy').is_file():
                width=config['candidate_block_size']
                mask=np.load(source/'actual.candidate_blocks.npy')
                expanded=np.repeat(mask,width,axis=1)[:,:c]
                assert expanded.shape==(t,c)
                for row,ids in enumerate(actual['indices']):
                    selected=ids[ids>=0].astype('i8')-offset
                    assert (expanded[row,selected]==1).all()
                record['candidate_source']=dict(storage='owner block mask',width=width,
                    positions_checked=True,all_visible_fit=True,owner_mask_sha256=hashlib.sha256((source/'actual.candidate_blocks.npy').read_bytes()).hexdigest())
            if a.compressor and position:
                assert np.array_equal(actual_key[:len(old_key)].view('u4'),old_key.view('u4'))
                record['index_history_bit_exact']=True
                if new_rows == 0:
                    plan = json.loads((out/'graph_plan.json').read_text())
                    output = plan['final_output_sources'][record['outputs'].index('k')]
                    segment, = output['segments']
                    binding, = (item for item in plan['input_sources']
                                if item['binding_index'] == segment['input_binding'])
                    assert binding['shape'] == list(old_key.shape) and binding['dtype'] == 'bf16'
                    assert segment['elements'] == old_key.size and segment['source_offset'] == 0
                    original = read_bf16(out/f"input{binding['binding_index']}.bin", old_key.shape)
                    np.testing.assert_array_equal(original.view('u4'), old_key.view('u4'))
                    record['unchanged_key_ingress_binding'] = binding['binding_index']
            fp4=score_reference(fp4_qdq(actual['q']),fp4_qdq(actual_key),actual['w'])
            np.save(out/'scores.fp4_qk_reference.npy',fp4)
            differences=[]
            for row in range(t):
                live=(position+row+1)//ratio
                if live>=2:differences.append(not np.array_equal(np.argsort(-actual['scores'][row,:live],kind='stable'),np.argsort(-fp4[row,:live],kind='stable')))
            bf16_set=topk_reference(actual['scores'],512,position,ratio,offset)
            fp4_set=topk_reference(fp4,512,position,ratio,offset)
            record['fp4_comparison']=dict(scope='Isolate official E2M1/E8M0 group32 Q/K QDQ on identical device pre-quantization Q/K; not full official FP8-activation inference',
                scores=metric(actual['scores'],fp4),visible_ranking_changed_queries=sum(differences),visible_ranking_queries=len(differences),
                official_topk_selected_set_changed_queries=int(np.any(bf16_set!=fp4_set,axis=1).sum()),
                note='Both references break cutoff ties by logical position; all visible positions are selected while C<=K.')
            causal=np.arange(c)[None,:] < ((position+np.arange(t)+1)//ratio)[:,None]
            record['fp4_comparison']['visible_scores']=metric(actual['scores'][causal],fp4[causal])
        record['status']='passed'
    except Exception as e:
        if record is not None:record.update(status='failed',error=str(e))
        raise
    finally:
        if record is not None:
            (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
            print(json.dumps({k:record[k] for k in ('status','metrics','selection','local_scores','fp4_comparison','timing','error') if k in record},indent=2),flush=True)

if __name__=='__main__':main()
