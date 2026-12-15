"""CSA Q and layer-local window KV via shared projection, norm and YaRN RoPE."""
import argparse,csv,json,hashlib,re
from pathlib import Path
import numpy as np
from deepseek_v41_swa_test import Model,check_native_projections
from deepseek_v41_indexer_test import execute,rotary
from deepseek_v41_qkv_reference import tensor,project_bf16_activation,norm
from import_deepseek_v41_layer0_qkv import REVISION,pinned_config
from import_deepseek_v41_sparse_attention import SPECS
from import_hf_decoder_layer import read_bf16,bf16

def write_projection_page_trace(out, graph):
    # Estimates use a projection-local cold origin; actual timestamps use the
    # invocation clock. Durations can be compared without aligning the origins.
    estimates={}
    for decision in graph['strategy_selections']:
        if decision.get('selected')=='bandwidth_fp8_weight_pages':
            for i,event in enumerate(decision['estimated_pages']):
                estimates[f"{decision['node']}.page{i}"]=event
    actual={}
    for line in (out/'execution.log').read_text().splitlines():
        if 'FTLPU executable page complete:' in line:
            event={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)}
            actual[event['binding'],event['page']]=event
    nodes={n['node']:n for n in graph['nodes']}
    columns=['node','binding','bank','estimated_bytes','estimated_launch_local','estimated_ready_local',
             'estimated_demand_local','estimated_wait','estimated_compute','scheduled_consumer',
             'actual_start','actual_ready','actual_transfer_cycles']
    with (out/'projection_pages.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(columns)
        for p in sorted(graph['weight_page_placements'],key=lambda p:p['consumer_node']):
            name=nodes[p['consumer_node']]['name']
            est=estimates.get(name,{})
            obs=actual.get((p['binding'],0),{})
            writer.writerow([name,p['binding'],p['bank'],
                *(est.get(k) for k in ('transfer_bytes','earliest_launch','ready','consumer_demand','wait','compute_cycles')),
                obs.get('consumer'),obs.get('actual_start'),obs.get('actual_ready'),
                obs['actual_ready']-obs['actual_start'] if obs else None])

def main():
    p=argparse.ArgumentParser(description=__doc__)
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
        record,actual=execute(a,m,list(gold),gold,{n:'bf16' for n in gold},
            f'layer{layer} real FP8 weights/BF16 activation Q and layer-local Window KV',metadata,export_columns=False)
        record['projection_structure']=check_native_projections(out,'qkv','bf16-activation',t)
        graph=json.loads((out/'graph_plan.json').read_text())
        write_projection_page_trace(out,graph)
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
