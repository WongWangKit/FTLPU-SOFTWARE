"""CSA Q and layer-local window KV via shared projection, norm and YaRN RoPE."""
import argparse,csv,json,hashlib,re
from bisect import bisect_right
from collections import Counter
from pathlib import Path
import numpy as np
from deepseek_v41_swa_test import Model,check_native_projections
from deepseek_v41_indexer_test import execute,rotary
from deepseek_v41_qkv_reference import tensor,project_bf16_activation,norm
from import_deepseek_v41_layer0_qkv import REVISION,pinned_config
from import_deepseek_v41_sparse_attention import SPECS
from import_hf_decoder_layer import read_bf16,bf16

def task_page_events(out, graph, record):
    # DeviceTaskImages retains the graph's binding indices. Task-local
    # cycle and page numbers restart, while the trace timestamps are shared.
    cuts = [image['schedule_start'] for image in record['tasks']]
    intervals = record['timing']['invocations']
    nodes = {n['node']: n for n in graph['nodes']}
    task_for = {p['binding']: bisect_right(cuts,nodes[p['consumer_node']]['nominal_start'])-1
                for p in graph['weight_page_placements']}
    events = {}
    wait_ends = Counter()
    with (out/'runtime.pipeline.csv').open(newline='',encoding='utf-8-sig') as src:
        for row in csv.DictReader(src):
            if row['resource'] == 'ICU.PageReadyWait':
                # A compressed row can represent equal waits in different tasks.
                length = int(row['end']) - int(row['start'])
                for j in range(int(row['outer_count'])):
                    end = int(row['end']) + j * int(row['outer_interval'])
                    skip = int(j == 0 and int(row['skip_first']) != 0)
                    for i in range(skip, int(row['inner_count'])):
                        wait_ends[end + i * int(row['inner_interval'])] += length
                continue
            if row['resource'] not in ('C2C.E.Prefetch','C2C.W.Prefetch'):
                continue
            detail = dict(re.findall(r'(\w+)=(\S+)',row['detail']))
            if 'bindings' not in detail:
                continue
            start, end = int(row['start']), int(row['end'])
            assert int(row['inner_count'])*int(row['outer_count']) == 1
            # transport_ready and actual_ready inside detail share a local
            # clock. Only the transfer interval itself is on the CSV clock.
            ready = end + int(detail['actual_ready']) - int(detail['transport_ready'])
            for binding in map(int,detail['bindings'].split('+')):
                if binding not in task_for:
                    continue
                task = task_for[binding]
                assert task >= 0
                origin = intervals[task][0]
                event = dict(task=task,page=int(detail['page']),bank=int(detail['bank']),
                             invocation_start=origin,consumer=int(detail['consumer_cycle']),
                             actual_start=start,transport_ready=end,actual_ready=ready,
                             start_relative_to_invocation=start-origin,ready_relative_to_invocation=ready-origin)
                if events.setdefault(binding, event) != event:
                    raise ValueError(f'Inconsistent runtime prefetch for task {task} binding {binding}')
    if task_for.keys() != events.keys():
        raise ValueError(f'Missing runtime weight page bindings: {task_for.keys()-events.keys()}')
    first = {}
    ends = Counter(event['transport_ready'] for event in events.values())
    for event in events.values():
        task, start = event['task'], event['actual_start']
        assert intervals[task][0] <= start < event['actual_ready'] <= intervals[task][1]
        first[task] = min(first.get(task, start), start)
    # Attribute a barrier only when its completion identifies one page.
    # These are raw wait events, not the utilization denominator, which
    # separately excludes waits that overlap productive arithmetic.
    for event in events.values():
        end = event['transport_ready']
        event['actual_task_start'] = int(event['actual_start'] == first[event['task']])
        event['actual_page_wait'] = wait_ends[end] if ends[end] == 1 else None
    return events


def write_projection_page_trace(out, graph, record=None):
    # Estimates use a projection-local cold origin; actual timestamps use the
    # invocation clock. Durations can be compared without aligning the origins.
    estimates={}
    for decision in graph['strategy_selections']:
        if decision.get('selected')=='bandwidth_fp8_weight_pages':
            for i,event in enumerate(decision['estimated_pages']):
                estimates[f"{decision['node']}.page{i}"]=event
    device = record and record.get('device_tasks')
    actual = task_page_events(out,graph,record) if device else {}
    if not device:
        for line in (out/'execution.log').read_text().splitlines():
            if 'FTLPU executable page complete:' in line:
                event={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)}
                if event['page']==0:
                    actual[event['binding']]=event
    nodes={n['node']:n for n in graph['nodes']}
    columns=['node','binding','bank','estimated_bytes','estimated_launch_local','estimated_ready_local',
             'estimated_demand_local','estimated_wait','estimated_compute','scheduled_consumer',
             'actual_start','actual_ready','actual_transfer_cycles']
    extra=['task','page','invocation_start','transport_ready','start_relative_to_invocation',
           'ready_relative_to_invocation','actual_task_start','actual_page_wait'] if device else []
    predicted=['mxm_runs','task_start','task_launch_cycles','task_wait'] if device else []
    with (out/'projection_pages.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(columns+extra+['estimated_'+k for k in predicted])
        for p in sorted(graph['weight_page_placements'],key=lambda p:p['consumer_node']):
            name=nodes[p['consumer_node']]['name']
            est=estimates.get(name,{})
            obs=actual.get(p['binding'],{})
            if device:
                assert obs['bank']==p['bank']
            writer.writerow([name,p['binding'],p['bank'],
                *(est.get(k) for k in ('transfer_bytes','earliest_launch','ready','consumer_demand','wait','compute_cycles')),
                obs.get('consumer'),obs.get('actual_start'),obs.get('actual_ready'),
                obs['actual_ready']-obs['actual_start'] if obs else None,*(obs[k] for k in extra),
                *(est.get(k) for k in predicted)])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device-tasks',action='store_true',help='Run the compiler-generated resident task package on the native backend')
    p.add_argument('--schedule-backend-dir',type=Path,help='Replay the generated Schedule with a matched encoder and runtime build')
    p.add_argument('--plan-compiler-dir',type=Path,help='Generate Plan IR with this compiler before binding it to the Kernel')
    p.add_argument('--projection-paging',choices=('capacity','bandwidth-uniform','bandwidth-local','bandwidth'),default='capacity')
    for n in ('build-dir','target-config','weights','output-dir'):p.add_argument('--'+n,type=Path,required=True)
    for n in ('input-run','reference'):p.add_argument('--'+n,type=Path)
    p.add_argument('--normalized-input',type=Path,help='BF16-valued output from the upstream attention RMSNorm')
    p.add_argument('--tokens',type=int,help='Length of a cold prompt within the local window')
    p.add_argument('--export-window-cache',action='store_true',help='Return the physical ring state also for the cold prompt')
    p.add_argument('--previous-qkv',type=Path,help='Append one decode token to the window from an accepted run')
    p.add_argument('--batch-position',type=int,help='Project one token for each of 32 requests at this absolute position; the core updates their rings')
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.device_tasks and (a.schedule_backend_dir or a.plan_compiler_dir):
        p.error('--device-tasks cannot be combined with Plan or Schedule replay')
    meta=json.loads((a.weights/'provenance.json').read_text());m=Model(out,False)
    layer=meta['layer']
    config=json.loads(pinned_config())['text_config'];yarn=config['rope_scaling']
    assert meta['revision']==REVISION and config['compress_ratios'][layer]>0
    position=0;t=32 if a.tokens is None else a.tokens
    weight_sha=hashlib.sha256((a.weights/'provenance.json').read_bytes()).hexdigest()
    capacity=config.get('sliding_window') or config['window_size']
    if t<1 or t>capacity or (a.previous_qkv and a.tokens is not None):p.error('Choose a cold length within the window, or supply the previous device run')
    if a.reference and t!=32:p.error('The external QKV reference fixture is S32')
    if a.previous_qkv:
        previous=json.loads((a.previous_qkv/'summary.json').read_text())
        assert previous['status']=='passed' and previous['layer']==layer and previous['weight_manifest']==weight_sha
        assert previous['signatures']['target']==hashlib.sha256(a.target_config.read_bytes()).hexdigest()
        position=previous.get('position',0)+previous['tokens'];t=1
        if 'window_cache' in previous['outputs']:
            old_window=np.load(a.previous_qkv/'actual.window_cache.npy')
        else:
            assert position==previous['tokens']<=capacity
            old_window=bf16(np.random.default_rng(41201).normal(0,.2,(capacity,512)).astype('f4'))
            old_window[:position]=np.load(a.previous_qkv/'actual.window_kv.npy')
        assert old_window.shape==(capacity,512)
    batch=a.batch_position is not None
    if batch:
        if a.previous_qkv or a.tokens or a.reference or a.export_window_cache or not a.normalized_input:
            p.error('B32 projections take the local RMSNorm output and return current KV rows')
        position=a.batch_position
        assert position>=0 and t==32
    positions=position+(np.zeros(t,dtype=int) if batch else np.arange(t))
    if a.normalized_input is not None:
        if a.input_run or a.reference:
            p.error('Choose one normalized activation source')
        x=np.load(a.normalized_input,allow_pickle=False)
        assert x.shape==(t,5120) and np.isfinite(x).all() and np.array_equal(x,bf16(x))
    elif a.input_run:
        if position:
            incoming=json.loads((a.input_run/'summary.json').read_text())
            assert incoming['status']=='passed' and incoming['layer']==layer and incoming['position']==position and incoming['tokens']==t
        x=read_bf16(a.input_run/'x.bin',(t,5120))
    else:
        x=bf16(np.random.default_rng(41200+layer).normal(0,.2,(position+t,5120)).astype('f4'))[position:]
    if a.reference:
        ref=json.loads((a.reference/'reference_summary.json').read_text());assert ref['status']=='reference_ready'
        assert position==0 and a.input_run and hashlib.sha256((a.input_run/'x.bin').read_bytes()).hexdigest()==ref['input_sha256']
        assert hashlib.sha256((a.weights/'provenance.json').read_bytes()).hexdigest()==ref['weights_provenance_sha256']
    opt=dict(theta=config['compress_rope_theta'],original=yarn['original_max_position_embeddings'],factor=yarn['factor'],beta_fast=yarn['beta_fast'],beta_slow=yarn['beta_slow'])
    m.input('x',x)
    weights={}
    for n,(suffix,dtype,shape) in SPECS.items():
        role=n if n in meta['tensors'] else 'attn_'+n
        assert meta['tensors'][role]['name']==f'layers.{layer}.attn.'+suffix
        if n=='attn_sink':continue
        weights[n]=tensor(a.weights,meta,role,dtype,tuple(shape))
        m.input(n,weights[n],{'BF16':'bf16','F8_E4M3':'f8E4M3FN','F8_E8M0':'f8E8M0FNU'}[dtype])
    qa=m.projection('q_a','x','wq_a','wq_a_scale',t,1280)
    qr=m.op('qr','rms_norm',[qa,'q_norm'],(t,1280),'axis=1:i64,epsilon=1.0e-20:f32')
    qb=m.projection('q_b',qr,'wq_b','wq_b_scale',t,32768)
    raw=m.projection('kv_raw','x','wkv','wkv_scale',t,512)
    kn=m.op('kn','rms_norm',[raw,'kv_norm'],(t,512),'axis=1:i64,epsilon=1.0e-20:f32')
    attrs=f'theta={opt["theta"]:.9e}:f32,yarn_original_length={opt["original"]}:i64,yarn_factor={opt["factor"]:.9e}:f32,yarn_beta_fast={opt["beta_fast"]:.9e}:f32,yarn_beta_slow={opt["beta_slow"]:.9e}:f32'
    for name,value,heads in [('q',qb,64),('window_kv',kn,1)]:
        shaped=m.reshape(name+'_heads',value,(t,heads,512))
        rotated=m.op(name+'_rope','rope',[shaped],(t,heads,512),f'heads={heads}:i64,head_dim=512:i64,rotary_dim=64:i64,rotary_offset=448:i64,interleaved=true,position_offset={position}:i64,position_stride={int(not batch)}:i64,'+attrs)
        m.reshape(name,rotated,(t,heads*512))
    if a.reference:
        gold=dict(q=np.load(a.reference/'q_reference.npy').reshape(32,32768),window_kv=np.load(a.reference/'window_kv_reference.npy'))
    else:
        def project(value,role):
            return project_bf16_activation(value,weights[role],weights[role+'_scale'])
        qr=norm(project(x,'wq_a'),weights['q_norm'],config['rms_norm_eps'])
        q=rotary(project(qr,'wq_b').reshape(t,64,512),positions,**opt)
        window=rotary(norm(project(x,'wkv'),weights['kv_norm'],config['rms_norm_eps']),positions,**opt)
        gold=dict(q=q.reshape(t,32768),window_kv=window)
    if (position and not batch) or a.export_window_cache:
        slot=position%capacity
        if not position:old_window=np.zeros((capacity,512),'f4')
        m.input('previous_window',old_window)
        m.op('window_cache','update_rows',['previous_window','window_kv'],old_window.shape,f'offset={slot}:i64',generic=True)
        gold['window_cache']=old_window.copy();gold['window_cache'][slot:slot+t]=gold['window_kv']
    record=None
    try:
        metadata=dict(layer=layer,tokens=t,position=position,weight_manifest=weight_sha,
            batch=t if batch else 1,sequence=1 if batch else t,
            input_source=str(a.normalized_input or a.input_run) if (a.normalized_input or a.input_run) else 'independent seeded post-attention-norm input',
            precision='BF16 activation and window cache; official FP8/E8M0 projection weights decoded to BF16; FP32 accumulation',
            limits={'relative_l2':.01,'cosine':.9999})
        if a.device_tasks:
            metadata['logical_macs_by_op']=dict(q_a=t*5120*1280,q_b=t*1280*32768,kv_raw=t*5120*512)
        record,actual=execute(a,m,list(gold),gold,{n:'bf16' for n in gold},
            f'layer{layer} real FP8 weights/BF16 activation Q and layer-local Window KV',metadata,export_columns=False)
        record['projection_structure']=check_native_projections(out,'qkv','bf16-activation',t)
        graph=json.loads((out/'graph_plan.json').read_text())
        write_projection_page_trace(out,graph,record)
        if a.projection_paging!='capacity' and t==32:
            plans={p['node']:p for p in graph['strategy_selections']
                   if p.get('selected')=='bandwidth_fp8_weight_pages'}
            handoffs=re.findall(r'projection_handoff = \{([^}]*)\}',(out/'plan.mlir').read_text())
            if a.projection_paging=='bandwidth':
                assert len(handoffs)==1, 'Only q_b and kv_raw are adjacent projections'
                timing={k:int(v) for k,v in re.findall(r'(\w+) = (\d+) : i64',handoffs[0])}
                assert timing['from_region']==plans['q_b']['region']
                assert timing['selected_cycles']<=timing['independent_widths_cycles']
                assert timing['serialized_boundary_after']<=timing['serialized_boundary_before']
                record['projection_handoff_estimate']=timing
            else:
                assert not handoffs
            for role,shape in record['projection_structure']['roles'].items():
                pages=plans[role]['estimated_pages']
                assert len(pages)==shape['page_count']
                assert sum(p['transfer_bytes'] for p in pages)==shape['full_k']*shape['output_columns']
                actual_widths=[entry['n'] for node in graph['nodes'] if node['name'].startswith(role+'.')
                               for entry in node.get('native_projections',[])]
                assert actual_widths==[page['columns'] for page in pages],(role,actual_widths)
                column=0
                for idx,page in enumerate(pages):
                    assert page['first_column']==column
                    column+=page['columns']
                    assert page['relative_slot']==idx%2
                    if idx:
                        assert page['earliest_launch']>=pages[idx-1]['ready']
                    if idx>=2:
                        assert page['earliest_launch']>=pages[idx-2]['slot_reusable']
        for name,value in record['metrics'].items():assert value['finite'] and value['relative_l2']<.01 and value['cosine']>.9999,(name,value)
        if (position and not batch) or a.export_window_cache:
            unchanged=(np.arange(capacity)<slot)|(np.arange(capacity)>=slot+t)
            np.testing.assert_array_equal(actual['window_cache'][unchanged].view('u4'),old_window[unchanged].view('u4'))
            np.testing.assert_array_equal(actual['window_cache'][slot:slot+t].view('u4'),actual['window_kv'].view('u4'))
            record['cache_update']=dict(position=position,slot=slot,history_and_guard_bits_exact=True,capacity=capacity)
        record['status']='passed'
    except Exception as e:
        if record:record.update(status='failed',error=str(e))
        raise
    finally:
        if record:(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record['metrics']),flush=True)

if __name__=='__main__':main()
