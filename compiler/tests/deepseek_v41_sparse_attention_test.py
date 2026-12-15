"""Linked causal KV ingress or device TopK -> C2C KV -> shared attention core.

The real case consumes earlier DEVICE Q/Window/Global KV outputs. The pruning
case changes scores without recompiling, checking data-dependent DDR addresses.
"""
import argparse,csv,hashlib,json,os,re,sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile
import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_indexer_test import topk_op,check_topk,recorded_index_layer
from deepseek_v41_sparse_attention_reference import sparse_reference,window_indices
from deepseek_v41_global_kv_test import official_global_fp4_qdq
from deepseek_v41_qkv_norm_test import run
from deepseek_v41_mhc_test import metric
from import_hf_decoder_layer import bf16,bf16_bits,read_bf16

def export_global_stores(folder,exporter,consumer,env):
    archive=folder/'executed_global_stores'
    names=(archive/'programs.txt').read_text().splitlines()
    assert names and len(names)==len(set(names))
    # Each recorded DDR writeback precedes this consumer. The ICU exporter
    # groups all load IDs into one CSV per queue, preserving the execution order.
    with TemporaryDirectory(dir=folder) as staging:
        for i,name in enumerate(names):
            copyfile(archive/name,Path(staging)/f'pre_execution_{i}.ftlpu')
        run([exporter,consumer,folder/'runtime_icu_programs'/'global_stores_and_consumer',
             '--pre-execution-dir',staging],folder/'global_stores.export.log',env)
    return {name:hashlib.sha256((archive/name).read_bytes()).hexdigest() for name in names}

def executed_indices(trace,tokens,slots,width,window_rows,global_rows,keep,position,ratio,index_base):
    """Verify the resolved index and every 32-byte KV read from the DMA engines."""
    ids=np.full((tokens,slots),-1,dtype=np.int64)
    reads=Counter()
    with trace.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['resource'] not in ('C2C.IndexResolved','C2C.IndexedKVRead'):continue
            fields=dict(re.findall(r'(index_ddr|address)=(\d+)',r['detail']))
            index=int(fields['index_ddr'])-index_base
            assert index>=0 and index%4==0 and r['induction']=='none'
            group,slot=divmod(index//32,slots)
            query=group*8+(index%32)//4
            addr=int(fields['address'])-((1<<40)+window_rows*width*2)
            half,offset=divmod(addr,global_rows*512)
            row,byte=divmod(offset,512)
            assert half in (0,1) and byte%32==0 and query<tokens
            n=int(r['inner_count'])*int(r['outer_count'])-int(r['skip_first'])
            if r['resource']=='C2C.IndexResolved':
                assert ids[query,slot] in (-1,row+window_rows)
                ids[query,slot]=row+window_rows
            else:
                reads[query,slot,row,half,byte]+=n
    expected=Counter()
    for q in range(tokens):
        visible=min(keep,global_rows,(position+q+1)//ratio)
        assert np.all(ids[q,:visible]>=window_rows) and np.all(ids[q,visible:]==-1)
        for slot in range(visible):
            for half in range(2):
                for byte in range(0,512,32):
                    expected[q,slot,int(ids[q,slot])-window_rows,half,byte]=1
    assert reads==expected,'executed indirect DMA beats do not cover both KV halves exactly once'
    return ids.astype('f4')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('build-dir','target-config','output-dir'):p.add_argument('--'+n,type=Path,required=True)
    for n in ('qkv-run','global-kv','indexer','reference'):p.add_argument('--'+n,type=Path)
    p.add_argument('--fixture',choices=('real','pruning','pruning-one','pruning-k512','producer-handoff','decoder-reuse','layer-reuse','csa-owner','l20-long-cache','scoring-dma-smoke'),default='real')
    p.add_argument('--source-results',type=Path,help='Passed L20 producer results for the long-cache decode probe')
    p.add_argument('--projected-inputs',type=Path,help='Position-aligned L20 device query and cache fixture')
    p.add_argument('--indexed-runner',type=Path,help='Override the indexed CModel runner from --build-dir')
    p.add_argument('--cache-rows',type=int,default=513)
    p.add_argument('--consumer-weights',type=Path,help='Main attention weights of a reuse layer')
    p.add_argument('--link-global-producer',action='store_true',help='Produce and consume global KV in one CModel DDR session')
    p.add_argument('--last-query',action='store_true',help='Check the final reuse query against the entire prefix')
    p.add_argument('--shared-prefill',action='store_true',
                   help='Run the complete cold all-visible query sequence in one raw-macro session')
    p.add_argument('--variant',type=int,choices=(0,1),default=0)
    p.add_argument('--reuse-compiled',action='store_true')
    p.add_argument('--validate-artifacts',action='store_true',
        help='Independently check existing L20 long-cache runtime artifacts without executing again')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--index-readback-control',action='store_true',
                   help='A/B control: explicitly publish and read the selected indices even when all visible rows fit')
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    exe=lambda group,name:(a.indexed_runner.resolve() if name=='indexed_attention_file_runner' and a.indexed_runner
                           else a.build_dir.resolve()/group/(name+('.exe' if os.name=='nt' else '')))
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')};env.update(FTLPU_SESSION_PROGRESS='1',FTLPU_GRAPH_PROGRESS='1')
    handoff=a.fixture=='producer-handoff'
    reuse=a.fixture in ('decoder-reuse','layer-reuse','csa-owner')
    if (a.last_query or a.link_global_producer) and not reuse:p.error('A checkpoint owner or reuse fixture is required')
    if a.shared_prefill and (not reuse or a.last_query or a.link_global_producer or a.prepare_only or a.reuse_compiled or a.index_readback_control):
        p.error('--shared-prefill requires the full cold owner/reuse fixture and its device outputs')
    produce_global=handoff or a.link_global_producer
    long_cache=a.fixture=='l20-long-cache'
    score_smoke=a.fixture=='scoring-dma-smoke'
    scored=long_cache or score_smoke
    replay=bool(a.projected_inputs) or score_smoke
    if a.projected_inputs and not long_cache:
        p.error('--projected-inputs requires --fixture l20-long-cache')
    if a.validate_artifacts and not (long_cache and a.reuse_compiled and a.projected_inputs):
        p.error('--validate-artifacts requires a position-aligned long-cache fixture and --reuse-compiled')
    if long_cache:
        if not a.source_results or a.index_readback_control or a.prepare_only:
            p.error('Long-cache probe requires --source-results and the device indexed DMA path')
        from deepseek_v41_long_decode_fixture import prepare
        q,window,global_kv,sinks,scores,indexer_inputs,history=prepare(a.source_results.resolve(),a.cache_rows,a.variant,a.projected_inputs)
        position=a.cache_rows-1;window_size=history['window'];keep=history['keep'];ratio=history['ratio']
        source_scope='L20 B1 projected-input cache probe, on-device Indexer scoring to sparse attention output'
    elif score_smoke:
        from deepseek_v41_indexer_test import score_reference
        rng=np.random.default_rng(411201)
        def sample(shape):return bf16(rng.normal(0,.2,shape).astype('f4'))
        indexer_inputs=(sample((1,2,32)),sample((3,32)),sample((1,2)))
        scores=score_reference(*indexer_inputs)
        q,window,global_kv=sample((1,2,512)),sample((1,512)),sample((3,512))
        sinks=np.zeros(2,'f4');position=2;window_size=1;keep=2;ratio=1
        source_scope='Small synthetic B1 indexed DMA and separate score readback regression'
    elif reuse:
        from import_deepseek_v41_layer0_qkv import pinned_config,REVISION
        config=json.loads(pinned_config())['text_config']
        meta=json.loads((a.consumer_weights/'provenance.json').read_text())
        layer=meta['layer']
        assert meta['revision']==REVISION
        owner=max(i for i in config['kv_source_layer_ids'] if i<=layer)
        index_owner=max(i for i in config['index_source_layer_ids'] if i<=layer)
        if a.fixture=='csa-owner':assert owner==index_owner==layer
        else:assert owner<layer and index_owner<=layer
        position=0;ratio=config['compress_ratios'][layer];keep=config['index_topk'];window_size=config['sliding_window'] if 'sliding_window' in config else config['window_size']
        assert ratio>0 and config['compress_ratios'][owner]==ratio
        h=config['num_attention_heads'];d=config['head_dim']
        sink=meta['tensors'].get('attn_sink') or meta['tensors']['attn_attn_sink'];path=a.consumer_weights/sink['file']
        assert sink['name']==f'layers.{layer}.attn.attn_sink' and sha(path)==sink['sha256']
        sinks=np.fromfile(path,'<f4');assert sinks.shape==(h,)
        gs=json.loads((a.global_kv/'summary.json').read_text())
        assert gs['status']=='passed' and gs['revision']==REVISION and gs['layer']==owner
        position=gs.get('position',gs.get('start_pos'))
        tokens=gs['tokens'];candidates=(position+tokens)//ratio
        incremental=position>0
        if incremental:
            assert tokens==1 and ratio in (1,2) and not (a.last_query or produce_global)
            global_file='actual.cache.npy';window_file='actual.window_cache.npy'
        else:
            global_file='actual.global_kv.npy';window_file='actual.window_kv.npy'
        global_kv=np.load(a.global_kv/global_file)
        if incremental:global_kv=global_kv[:candidates]
        assert global_kv.shape==(candidates,d) and 0<candidates<=keep
        if a.prepare_only:
            q=np.zeros((tokens,h,d),'f4');window=np.zeros((window_size if incremental else tokens,d),'f4');scores=np.zeros((tokens,candidates),'f4')
        else:
            iq=json.loads((a.indexer/'summary.json').read_text());qp=json.loads((a.qkv_run/'summary.json').read_text())
            assert iq['status']==qp['status']=='passed' and iq['revision']==qp['revision']==REVISION
            assert recorded_index_layer(a.indexer,iq)==index_owner
            assert qp['layer']==layer and iq['tokens']==qp['tokens']==tokens
            assert iq.get('position',0)==qp.get('position',0)==position
            if a.fixture=='csa-owner':
                assert sha(a.qkv_run/'x.bin')==sha(a.global_kv/'x.bin')==sha(a.indexer/'x.bin')
            elif index_owner==layer:
                assert sha(a.qkv_run/'x.bin')==sha(a.indexer/'x.bin')
            assert qp['weight_manifest']==sha(a.consumer_weights/'provenance.json')
            q=np.load(a.qkv_run/'actual.q.npy').reshape(tokens,h,d);window=np.load(a.qkv_run/window_file)
            scores=np.load(a.indexer/'actual.scores.npy')
            published=np.load(a.indexer/'actual.indices.npy')
            assert iq['offset']==len(window) and scores.shape==(tokens,candidates)
            check_topk(published,scores,keep,position,ratio,len(window))
        source_scope=f'L{layer} T{tokens} at position {position}, attention core with its local Q/window and L{owner} global KV; all causally visible rows fit TopK'
        if a.last_query:
            q=q[-1:];scores=scores[-1:];position=tokens-1
            if not a.prepare_only:published=published[-1:]
            source_scope+=f'; final query at position {position}'
    elif a.fixture=='real' or handoff:
        assert all((a.qkv_run,a.global_kv,a.indexer,a.reference))
        for folder in (a.global_kv,a.indexer):assert json.loads((folder/'summary.json').read_text())['status']=='passed'
        qkv_ready=json.loads((a.qkv_run/'summary.json').read_text())['status']=='passed'
        assert qkv_ready or a.prepare_only,'Device Q/KV must pass before execution'
        q=np.load(a.qkv_run/'actual.q.npy' if qkv_ready else a.reference/'q_reference.npy').reshape(32,64,512)
        window=np.load(a.qkv_run/'actual.window_kv.npy' if qkv_ready else a.reference/'window_kv_reference.npy');global_kv=np.load(a.global_kv/'actual.global_kv.npy')
        scores=np.load(a.indexer/'actual.scores.npy').astype('f4');sinks=np.load(a.reference/'sinks.npy')
        position=0;window_size=128;ratio=2;keep=512
        producer=json.loads((a.global_kv/'summary.json').read_text())['layer']
        if qkv_ready:
            assert sha(a.qkv_run/'x.bin')==sha(a.global_kv/'x.bin')==sha(a.indexer/'x.bin')
        source_scope=f'real layer{producer} main Q/Window KV, Compressor Global KV and Indexer scores from separate passed device tests'
        if handoff:
            # Exercise score-dependent selection on the real 16-row cold cache.
            # K6 and two query heads deliberately keep this a transport test.
            q=q[-1:,:2];scores=scores[-1:];sinks=sinks[:2];position=len(window)-1;keep=6
            source_scope='real seq32 layer2 Compressor/RoPE -> BF16 Global KV DDR -> final query, two heads, test K6'
    else:
        rng=np.random.default_rng(411202)
        tokens,candidates,position,window_size,keep=(1,513,1025,128,512) if a.fixture=='pruning-k512' else (32,17,40,4,6)
        if a.fixture=='pruning-one':tokens=1
        ratio=2
        q=bf16(rng.normal(0,.3,(tokens,2,512)).astype('f4'))
        window=bf16(rng.normal(0,.5,(position+tokens,512)).astype('f4'))
        global_kv=bf16(rng.normal(0,.5,(candidates,512)).astype('f4'));sinks=np.array([.25,-.75],dtype='f4')
        scores=rng.normal(size=(tokens,candidates)).astype('f4')*(1 if a.variant==0 else -1)
        source_scope=f'synthetic dynamic-pruning core: T{tokens}, C{candidates} > K{keep}, D512, window{window_size}'
    t,h,d=q.shape;c=len(global_kv);w=len(window);slots=min(c,keep)
    cfg=a.target_config.resolve()
    def compile_model(m,outputs):
        m.write(outputs);kernel=m.folder/'kernel.mlir'
        kernel.write_text(kernel.read_text().replace('module attributes {','module attributes {ftlpu.native_output_pieces=true,',1))
        run([exe('compiler','ftlpu-compile'),'--input',kernel,'--input-stage','kernel','--target-config',cfg,'--icu-compression','raw-macro','--output',m.folder/'program.ftlpu'],m.folder/'compile.log',env)
        plan=json.loads((m.folder/'graph_plan.json').read_text())
        assert all(name not in json.dumps(plan) for name in ('distributed16','distributed_16'))
    if a.shared_prefill:
        if (position != 0 or t <= 1 or w != t or c != t // ratio or c > keep
                or any(r.get('batch', 1) != 1 for r in (gs, iq, qp))):
            p.error('--shared-prefill requires a cold sequence with every visible global row selected')
        from deepseek_v41_qkv_norm_test import trace_times
        local=window_indices(t,0,window_size)
        row = np.arange(c)
        visible = np.arange(1,t+1)[:,None] // ratio
        linked_indices = np.where(row < visible, w + row, -1).astype('f4')
        np.testing.assert_array_equal(linked_indices, published)
        indices=np.concatenate((local,published.astype('i8')),axis=1)
        kv=np.concatenate((window,global_kv))
        oracle=sparse_reference(q,kv,indices,sinks)
        q_ref=np.load(a.qkv_run/'q.expected.npy').reshape(t,h,d)
        kv_ref=np.concatenate((np.load(a.qkv_run/'window_kv.expected.npy').reshape(w,d),
                               np.load(a.global_kv/'global_kv.expected.npy').reshape(c,d)))
        cumulative=sparse_reference(q_ref,kv_ref,indices,sinks)
        m=Model(out,False)
        m.input('query',q.reshape(1,t,h,d))
        m.input('cache',kv.reshape(1,w+c,1,d))
        attrs=(f'scale={d**-.5:.9e}:f32,causal=true,query_position=0:i64,sliding_window={window_size}:i64,'
               f'global_prefix_stride={ratio}:i64,attention_sinks=array<f32:'+','.join(f'{s:.9e}' for s in sinks)+'>')
        m.op('attention','dense_attention',['query','cache','cache'],(1,t,h,d),attrs)
        m.reshape('context','attention',(t*h,d))
        record=dict(scope=source_scope,raw_macro=True,fixture=a.fixture,layer=layer,batch=1,tokens=t,heads=h,width=d,position=position,
            global_kv_owner=owner,index_owner=index_owner,global_rows=c,topk=keep,
            logical_kv_rows=w+c,visible_query_key_pairs=int(np.count_nonzero(indices>=0)),revision=REVISION,
            selection_mode='static_causal_ranges',program_kind='shared_prefill',limits=dict(relative_l2=.01,cosine=.9999),
            command=[sys.executable,*sys.argv],target_sha256=sha(cfg),
            device_fixture_sha256={str(p):sha(p) for p in (a.qkv_run/'actual.q.npy',a.qkv_run/window_file,
                a.global_kv/global_file,a.indexer/'actual.indices.npy',path)})
        (out/'summary.json').write_text(json.dumps(dict(record,status='compiling'),indent=2))
        (out/'target_config.json').write_bytes(cfg.read_bytes())
        compile_model(m,['context'])
        (out/'requests.txt').write_text(f'{t} {d} {w} {c} {position} {window_size} {ratio} {keep}\n')
        bf16_bits(window).tofile(out/'window_kv.bin')
        bf16_bits(global_kv).tofile(out/'global_kv.bin')
        linker=exe('compiler','ftlpu_link_attention_ingress')
        runner=exe('runtime','indexed_attention_file_runner')
        run([linker,'--shared-prefill',out/'requests.txt',str(1<<40),out/'kv_ingress.plan',out/'program.ftlpu'],
            out/'link_ingress.log',env)
        (out/'summary.json').write_text(json.dumps(dict(record,status='executing'),indent=2))
        run([runner,out,'--shared-prefill'],out/'execution.log',env)
        binary=out/'invocation_programs/invocation0.ftlpu'
        run([exe('runtime','ftlpu_icu_program_export'),binary,out/'runtime_icu_programs',
            '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        actual=read_bf16(out/'actual.0.bin',(t,h,d))
        record['metrics']={'context':metric(actual,oracle)}
        record['timing']=trace_times(out/'runtime.pipeline.csv')
        record['runtime']=json.loads((out/'execution.json').read_text())
        record['signatures']={str(p.name):sha(p) for p in (runner,linker,exe('compiler','ftlpu-compile'),binary)}
        with (out/'runtime.pipeline.csv').open(newline='') as stream:
            invocations=sum(int(r['inner_count'])*int(r['outer_count'])-int(r['skip_first'])
                for r in csv.DictReader(stream) if r['resource']=='Session.Invocation')
        assert invocations==1 and record['runtime']['host_operations']==0
        assert record['runtime']['table_input_rows']==w+c and record['runtime']['table_input_physical_bytes']==2*(w+c)*d
        assert record['runtime']['table_address_plan_us']==0 and record['runtime']['index_readback_cycles']==0
        with (out/'selected_addresses.csv').open(newline='') as stream:
            observed=[(int(r['row']),int(r['ddr_address'])) for r in csv.DictReader(stream)]
        assert observed==[(i,(1<<40)+2*i*d) for i in range(w+c)]
        record['address_check']=dict(passed=True,requested_rows=len(observed),from_actual_device_indices=False)
        record['published_index_check']='Shared causal views match the independently published indexer rows for every query.'
        record['invocations']=invocations
        record['per_query']=[metric(actual[i],oracle[i]) for i in range(t)]
        record['metrics']['qkv_global_kv_and_core_accumulated']=metric(actual,cumulative)
        fp4=sparse_reference(q,np.concatenate((window,official_global_fp4_qdq(global_kv))),indices,sinks)
        record['global_fp4_difference']=dict(scope='Only Global KV changes from BF16 to group16 FP4 QDQ.',context=metric(oracle,fp4))
        record['status']='passed' if all(v['finite'] and v['relative_l2']<.01 and v['cosine']>.9999
            for v in [*record['metrics'].values(),*record['per_query']]) else 'failed'
        np.save(out/'actual.context.npy',actual)
        np.save(out/'linked.indices.npy',linked_indices)
        np.save(out/'context.expected.npy',oracle)
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        assert record['status']=='passed',record['metrics']
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
        from lpu32_trace_utilization import measure_model_compute
        macs=h*d*record['visible_query_key_pairs']
        usage=measure_model_compute(out,record['timing']['cold_cycles_through_compute'],1,1024,{'QK':macs,'PV':macs})
        (out/'fu_utilization.json').write_text(json.dumps(usage,indent=2)+'\n')
        return
    lengths=[min(window_size,position+i+1)+min(keep,c,(position+i+1)//ratio) for i in range(t)]
    request=f'{t} {d} {w} {c} {position} {window_size} {ratio} {keep}\n'
    fixture_files={'scores.bin':scores,'window_kv.bin':bf16_bits(window)}
    if not produce_global:fixture_files['global_kv.bin']=bf16_bits(global_kv)
    for i in range(t):fixture_files[f'query{i}.bin']=bf16_bits(q[i])
    if a.validate_artifacts:
        assert (out/'requests.txt').read_text()==request
        for name,value in fixture_files.items():
            assert (out/name).read_bytes()==value.tobytes(),name
    else:
        (out/'requests.txt').write_text(request)
        for name,value in fixture_files.items():value.tofile(out/name)
    record=dict(status='preparing',scope=source_scope,fixture=a.fixture,variant=a.variant,
        tokens=t,heads=h,width=d,global_rows=c,topk=keep,position=position,raw_macro=True,
        precision='BF16 Q/Window/Global KV and output; FP32 accumulation; existing shared attention BF16 score/probability boundaries',
        boundary='LPU TopK -> C2C numeric FP32 index readback -> C++ address-only planning -> C2C BF16 rows -> LPU attention',
        limits=dict(relative_l2=.01,cosine=.9999),command=[sys.executable,*sys.argv],
        limitations=['Input Q/KV cache and Indexer scores are fixtures; their prior producer execution/export times are separate',
            'DDR full-cache fixture initialization is not a timed device export or persistent cache ABI test',
            'No inverse output RoPE/O_A/O_B, mHC, FFN or full layer/model claim'])
    if handoff:
        record['limitations']=['Q, Window KV and scores are prior device outputs. Global KV is produced and stored in this run.',
                               'Final query only, two heads, test K6; input/output projections and MoE are outside this test.']
    if long_cache:
        record.update(layer=history['layer'],revision=history['revision'],history=history,
            limitations=[history['cache_fixture'],'Cache fixture initialization is outside the measured interval.',
                'Starts at projected Indexer/main Q and physical caches; excludes previous layers, cache append and output projections.'])
    if a.fixture=='real' or handoff:
        record.update(layer=producer)
    if reuse:
        record.update(layer=layer,global_kv_owner=owner,index_owner=index_owner,revision=REVISION)
        if produce_global:record['limitations']=['Local Q and window supplied from prior device run; Global KV is produced and stored in this session.','Short prefix fits all visible rows.','No output projection, residual path or MoE.']
        if not a.prepare_only:
            record['device_fixture_sha256']={str(p):sha(p) for p in (a.qkv_run/'actual.q.npy',a.qkv_run/window_file,a.global_kv/global_file,a.indexer/'actual.indices.npy')}
    if (a.fixture=='real' or handoff) and qkv_ready:
        record['device_fixture_sha256']={str(path):sha(path) for path in (
            a.qkv_run/'actual.q.npy',a.qkv_run/'actual.window_kv.npy',a.global_kv/'actual.global_kv.npy',a.indexer/'actual.scores.npy')}
    try:
        if not a.reuse_compiled:
            for length in sorted(set(lengths)):
                folder=out/f'core{length}';folder.mkdir(exist_ok=True);m=Model(folder,False)
                m.input('q',np.zeros((1,1,h,d),dtype='f4'));m.input('kv',np.zeros((1,length,1,d),dtype='f4'))
                m.op('context','dense_attention',['q','kv','kv'],(1,1,h,d),f'scale={d**-.5:.9e}:f32,causal=false,query_position=0:i64,attention_sinks=array<f32:'+','.join(f'{v:.9e}' for v in sinks)+'>')
                m.reshape('context_rows','context',(h,d))
                compile_model(m,['context_rows']);print('compiled selected length',length,flush=True)
        consumer_paths=[out/f'core{n}'/'program.ftlpu' for n in lengths]
        link=out/'kv_ingress.plan'
        if not a.validate_artifacts:
            run([exe('compiler','ftlpu_link_attention_ingress'),out/'requests.txt',str(1<<40),link,*consumer_paths],
                out/'link_ingress.log',env)
        with link.open() as plan:
            version,mode,_,index_base=plan.readline().split()
            assert version=='causal_kv_v2'
        all_visible=mode=='static'
        indirect=not all_visible and not a.index_readback_control
        fixed=all_visible and not a.index_readback_control
        if not a.reuse_compiled and not fixed:
            folder=out/'topk';folder.mkdir(exist_ok=True);m=Model(folder,False)
            if scored:
                operands=[m.input(name,value) for name,value in zip(('index_q','index_k','head_weights'),indexer_inputs)]
                m.op('scores','indexer_scores',operands,(t,c),generic=True)
            else:m.input('scores',scores,'f32')
            if indirect:
                exported=m.op('index_bytes','position_topk',['scores'],(((t+7)//8)*slots,32),
                    f'k={keep}:i64,query_position={position}:i64,compress_ratio={ratio}:i64,offset=0:i64,ftlpu.dma_index_bytes',
                    dtype='f32',generic=True)
            else:
                topk_op(m,'indices','scores',t,c,keep,position,ratio,w)
                m.op('index_columns','transpose',['indices'],(slots,t),'permutation=array<i64:1,0>',dtype='f32',generic=True)
                exported='index_columns'
                if all_visible:
                    exported=m.op('publish_indices','vector_alu',[exported,exported],(slots,t),
                        'kind="multiply",use_immediate=true,immediate=1.0:f32,reduce=false',dtype='f32',generic=True)
            compile_model(m,[exported,'scores'] if replay else [exported])
        used=set(consumer_paths)
        if not fixed:used.add(out/'topk/program.ftlpu')
        index_pages=[]
        if indirect:
            if not a.validate_artifacts:
                run([exe('compiler','ftlpu_link_attention_ingress'),'--index-store',out/'topk/program.ftlpu',
                     index_base,out/'index_store.list'],out/'link_store.log',env)
            index_pages=(out/'index_store.list').read_text().splitlines()
            assert index_pages
            used.update(out/name for name in index_pages)
        if produce_global:
            # Recompile the producer with the same FIFO SXM ISA as the consumer.
            producer=out/'global_producer'/'program.ftlpu'
            if not a.reuse_compiled:
                producer.parent.mkdir(exist_ok=True)
                kernel=producer.with_name('kernel.mlir')
                source_ir=(a.global_kv/'kernel.mlir').read_text()
                source_ir,n=re.subn(r'ftlpu\.artifact_directory\s*=\s*"[^"]+"',
                    lambda _:f'ftlpu.artifact_directory="{producer.parent.as_posix()}"',source_ir,count=1)
                if n!=1:raise ValueError('Global KV producer has no artifact directory')
                kernel.write_text(source_ir)
                run([exe('compiler','ftlpu-compile'),'--input',kernel,'--input-stage','kernel',
                     '--target-config',cfg,'--icu-compression','raw-macro','--output',producer],
                    producer.with_name('compile.log'),env)
            source=json.loads((a.global_kv/'summary.json').read_text())
            assert source.get('start_pos',source.get('position'))==0 and source.get('update_rows',source['tokens'])==c and source['status']=='passed'
            output_id=source['outputs'].index('global_kv')
            run([exe('compiler','ftlpu_link_attention_ingress'),'--global-store-rows' if fixed else '--global-store',producer,str(output_id),
                 str((1<<40)+w*d*2),str(c),'0',out/'global_store.list'],out/'link_global.log',env)
            store_list=out/'global_store.list'
            used.update(out/name for name in store_list.read_text().splitlines())
            used.update((producer,store_list));record['global_producer_program_sha256']=sha(producer)
        if not a.reuse_compiled:
            programs={str(p.relative_to(out)):sha(p) for p in sorted(used)}
            (out/'compiled_manifest.json').write_text(json.dumps(dict(target=sha(cfg),programs=programs,tokens=t,heads=h,width=d,position=position,global_rows=c,keep=keep,window=window_size,sinks=sinks.tolist(),scores_sha256=sha(out/'scores.bin')),indent=2)+'\n')
        manifest=json.loads((out/'compiled_manifest.json').read_text())
        assert manifest['target']==sha(cfg) and manifest['sinks']==sinks.tolist()
        if scored:
            for name,value in zip(('index_q','index_k','head_weights'),indexer_inputs):
                if (out/'topk'/(name+'.bin')).read_bytes()!=bf16_bits(value).astype('<u2').tobytes():
                    raise ValueError('Index scoring inputs changed; recompile to repack '+name)
        if not fixed:
            assert manifest['scores_sha256']==sha(out/'scores.bin'),'Changed score fixtures must be repacked by the C++ compiler; verify identical instruction hashes across runs'
        assert [manifest[n] for n in ('tokens','heads','width','position','global_rows','keep','window')]==[t,h,d,position,c,keep,window_size]
        programs={str(p.relative_to(out)):sha(p) for p in sorted(used)}
        assert all(manifest['programs'][name]==digest for name,digest in programs.items())
        if a.validate_artifacts:
            assert manifest['ingress_plan_sha256']==sha(link)
        else:
            manifest.update(programs=programs,ingress_plan_sha256=sha(link))
            (out/'compiled_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        if fixed:
            record['boundary']='compile-time causal window/global row ranges -> linked C2C DDR ingress -> LPU attention'
        if indirect:record['boundary']='device TopK -> synchronized u32 DDR store -> indexed C2C BF16 half tables -> LPU attention'
        if long_cache:
            record['boundary']='Device Indexer scores -> position TopK -> u32 DDR store -> indexed C2C BF16 halves -> shared attention'
        record['selection_mode']='static_causal_ranges' if fixed else 'device_indexed_dma' if indirect else 'device_topk'
        last_invocation=(t-1 if fixed else t+len(index_pages))+int(produce_global)
        record['programs']=manifest['programs'];record['target_sha256']=sha(cfg)
        record['runner_sha256']=sha(exe('runtime','indexed_attention_file_runner'))
        if a.prepare_only:record['status']='compiled_only';return
        record_path=out/('validated_artifacts.json' if a.validate_artifacts else 'summary.json')
        record['status']='validating' if a.validate_artifacts else 'executing'
        record_path.write_text(json.dumps(record,indent=2)+'\n')
        control_args=['--index-readback-control'] if a.index_readback_control else []
        if produce_global:control_args=['--global-producer',producer]
        runner=exe('runtime','indexed_attention_file_runner')
        if a.validate_artifacts:
            record['validation_only']=True
        elif replay:
            # Replay the same linked index program for diagnostics in an
            # independent CModel. Its C2C readback cannot change the timed run.
            with ThreadPoolExecutor(max_workers=2) as pool:
                audit_run=pool.submit(run,[runner,out,'--capture-index-scores'],out/'score_diagnostic.log',env)
                run([runner,out,*control_args],out/'execution.log',env)
                audit_run.result()
        else:
            run([runner,out,*control_args],out/'execution.log',env)
        addresses=list(csv.DictReader((out/'selected_addresses.csv').open()))
        if indirect:
            indices=executed_indices(out/'runtime.pipeline.csv',t,slots,d,w,c,keep,position,ratio,int(index_base))
        elif fixed:
            indices=np.full((t,slots),-1,dtype='f4')
            for i in range(t):
                global_ids=[int(e['row']) for e in addresses if int(e['query'])==i and int(e['row'])>=w]
                indices[i,:len(global_ids)]=global_ids
            for obsolete in ('actual.indices.bin','actual.indices.npy',f'invocation_programs/invocation{last_invocation+1}.ftlpu'):
                (out/obsolete).unlink(missing_ok=True)
        else:
            indices=np.fromfile(out/'actual.indices.bin','<f4').reshape(t,slots)
        record['selection']=check_topk(indices,scores,keep,position,ratio,w)
        if scored:
            ranked=np.lexsort((np.arange(c),-scores[0]))
            cutoff=scores[0,ranked[keep-1]]
            device_selected=indices[0].astype('i8')-w
            expected=np.sort(ranked[:keep])
            record['selection'].update(checked_against='independent BF16 Indexer reference, including deterministic position tie-break',
                threshold=float(cutoff),strictly_above=int((scores[0]>cutoff).sum()),
                tied_at_threshold=int((scores[0]==cutoff).sum()),min_selected_score=float(scores[0,device_selected].min()),
                evicted=np.setdiff1d(np.arange(c),device_selected).tolist())
            np.testing.assert_array_equal(device_selected,expected)
            if replay:
                audit=out/'score_diagnostic'
                run([exe('runtime','ftlpu_icu_program_export'),audit/'actual.runtime.ftlpu',audit/'runtime_icu_programs',
                    '--pre-execution-dir',audit/'actual.pre_execution','--compute-imem-segments'],audit/'export.log',env)
                assert sha(audit/'actual.runtime.ftlpu')==sha(out/'invocation_programs/invocation0.ftlpu')
                device_scores=read_bf16(audit/'actual.scores.bin',(t,c))
                np.save(out/'actual.scores.npy',device_scores)
                np.save(out/'scores.expected.npy',scores)
                score_metrics=metric(device_scores,scores)
                assert score_metrics['finite'] and score_metrics['relative_l2']<.01 and score_metrics['cosine']>.9999,score_metrics
                device_rank=np.lexsort((np.arange(c),-device_scores[0]))
                np.testing.assert_array_equal(device_selected,np.sort(device_rank[:keep]))
                record['selection'].update(diagnostic_score_metrics=score_metrics,device_score_cutoff=float(device_scores[0,device_rank[keep-1]]),
                    different_score_elements=int(np.count_nonzero(device_scores!=scores)),scores_checked=c)
                record['selection']['score_diagnostic_replay']=dict(
                    program_sha256=sha(audit/'actual.runtime.ftlpu'),
                    separate_from_timed_execution=True,**json.loads((audit/'execution.json').read_text()))
        if reuse:
            np.testing.assert_array_equal(indices,published)
            record['published_index_check']='Device-issued fixed ranges equal the independently published owner indices for every token (C<=K).'
        local=window_indices(t,position,window_size)
        # Independent oracle: the input is a physical ring for single-step handoffs.
        if scored or (reuse and incremental):
            local=np.where(local>=0,local%w,-1)
        combined=np.concatenate((local,indices.astype('i8')),axis=1)
        kv=np.concatenate((window,global_kv));gold=sparse_reference(q,kv,combined,sinks)
        blocked=sparse_reference(q,kv,combined,sinks,official_blocks=True)
        actual=np.stack([read_bf16(out/f'actual.context{i}.bin',(h,d)) for i in range(t)])
        np.save(out/'actual.context.npy',actual);np.save(out/('linked.indices.npy' if fixed else 'dma.indices.npy' if indirect else 'actual.indices.npy'),indices);np.save(out/'context.expected.npy',gold)
        record['metrics']=dict(context=metric(actual,gold),block64_reference=metric(actual,blocked))
        if a.projected_inputs:
            from deepseek_v41_long_decode_reference import periodic_reference,check_periodic_reference
            reference=periodic_reference(a.projected_inputs,a.source_results)
            record['checkpoint_reference']=check_periodic_reference(reference,query=q,window_ring=window,global_kv=global_kv,
                index_q=indexer_inputs[0],index_k=indexer_inputs[1],index_w=indexer_inputs[2],scores=device_scores,
                indices=indices,context=actual,scores_source='C2C readback in identical raw-macro Indexer diagnostic replay')
        if a.fixture=='real':
            cumulative=metric(actual,np.load(a.reference/'context_fp64_reference.npy'))
            assert cumulative['finite'] and cumulative['relative_l2']<.01 and cumulative['cosine']>.9999,cumulative
            record['metrics']['qkv_and_core_accumulated']=cumulative
        if reuse and (a.global_kv/('cache.expected.npy' if incremental else 'global_kv.expected.npy')).is_file():
            # All visible positions fit K in this fixture, so the reference
            # can construct its entire causal row set independently of the device.
            ref_start=tokens-t if a.last_query else 0
            query_gold=np.load(a.qkv_run/'q.expected.npy').reshape(tokens,h,d)[ref_start:ref_start+t]
            kv_gold=np.concatenate((np.load(a.qkv_run/('window_cache.expected.npy' if incremental else 'window_kv.expected.npy')),
                                    np.load(a.global_kv/('cache.expected.npy' if incremental else 'global_kv.expected.npy'))[:c]))
            global_ids=np.full((t,slots),-1,dtype='i8')
            for i in range(t):
                count=min(c,(position+i+1)//ratio)
                global_ids[i,:count]=w+np.arange(count)
            full_ids=np.concatenate((local,global_ids),axis=1)
            cumulative=metric(actual,sparse_reference(query_gold,kv_gold,full_ids,sinks))
            record['metrics']['qkv_global_kv_and_core_accumulated']=cumulative
            assert cumulative['finite'] and cumulative['relative_l2']<.01 and cumulative['cosine']>.9999,cumulative
        if a.fixture=='real' or handoff or reuse or long_cache:
            fp4=sparse_reference(q,np.concatenate((window,official_global_fp4_qdq(global_kv))),combined,sinks)
            record['global_fp4_difference']=dict(scope='same device Q/Window KV and selected indices; only Global KV group16 FP4 QDQ differs; not a model quality metric',context=metric(gold,fp4))
        if long_cache:
            from deepseek_v41_long_decode_fixture import index_fp4_comparison
            record['index_fp4_difference']=index_fp4_comparison(device_scores if a.projected_inputs else scores,
                indexer_inputs,device_selected,q,window,global_kv,local,sinks,keep)
        per_query=[metric(actual[i],gold[i]) for i in range(t)]
        record['per_query']=per_query
        for m in [record['metrics']['context'],*per_query]:assert m['finite'] and m['relative_l2']<.01 and m['cosine']>.9999,m
        expected=[(i,slot,int(row),(1<<40)+int(row)*d*2) for i in range(t) for slot,row in enumerate(combined[i][combined[i]>=0])]
        observed=[tuple(int(e[k]) for k in ('query','slot','row','ddr_address')) for e in addresses]
        if indirect:expected_logged=[row for row in expected if row[2]<w]
        else:expected_logged=expected
        assert observed==expected_logged,'C2C request addresses do not match causal row selection'
        record['address_check']=dict(passed=True,requested_rows=len(expected),from_actual_device_indices=not fixed,indirect_dma_beats_checked=indirect)
        runtime=json.loads((out/'execution.json').read_text());assert runtime['host_operations']==0 and runtime['table_input_rows']==len(expected)
        if fixed or indirect:
            assert all(runtime[n]==0 for n in ('index_readback_cycles','index_readback_logical_bytes','index_address_decode_us','table_address_plan_us'))
        else:
            assert runtime['index_readback_logical_bytes']==t*slots*4 and runtime['index_readback_cycles']>0
        if produce_global:
            assert runtime['global_store_cycles']>0
            kv_bytes=bf16_bits(global_kv).astype('<u2').view('u1').reshape(c,2,256,2)
            expected_image=(kv_bytes.transpose(0,3,1,2) if fixed else kv_bytes.transpose(1,0,3,2)).tobytes()
            assert (out/'observed_global_halves.bin').read_bytes()==expected_image,'persisted Global KV half tables differ'
            record['global_cache_check']=dict(rows=c,width=d,bytes=len(expected_image),bit_exact=True,
                same_session=True,layout='contiguous planar rows' if fixed else 'two planar half tables')
        record['runtime']=runtime
        ends=[];intervals={}
        with (out/'runtime.pipeline.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                start=int(row['start']);end=int(row['end'])+(int(row['inner_count'])-1)*int(row['inner_interval'])+(int(row['outer_count'])-1)*int(row['outer_interval'])
                ends.append(end);intervals[row['resource']]=intervals.get(row['resource'],0)+(int(row['end'])-start)*(int(row['inner_count'])*int(row['outer_count'])-int(row['skip_first']))
        hz=json.loads(cfg.read_text())['external_memory']['lpu_clock_mhz']
        record['timing']=dict(trace_end_exclusive=max(ends),device_total_ms=max(ends)/(hz*1000),
            invocation_cycles=intervals.get('Session.Invocation',0),index_readback_cycles=runtime['index_readback_cycles'],
            kv_ingress_cycles=runtime['table_input_cycles'],index_store_cycles=runtime.get('index_store_cycles',0),
            global_store_cycles=runtime.get('global_store_cycles',0),
            context_readback_cycles=runtime['c2c_egress_cycles']-runtime['index_readback_cycles']-runtime.get('index_store_cycles',0)-runtime.get('global_store_cycles',0),
            cpu_address_us=runtime['index_address_decode_us']+runtime['table_address_plan_us'])
        if fixed:
            # Older runs included an extra index invocation. Remove only its generated export files.
            stale=out/'runtime_icu_programs'/f'invocation{last_invocation+1}'
            if stale.is_dir():
                for artifact in stale.iterdir():
                    if artifact.name.endswith(('.icu.csv','.imem.bin')) or artifact.name in (
                        'index.csv','program.json','README.txt','compute_imem_segments.csv'):
                        artifact.unlink()
                if not any(stale.iterdir()):stale.rmdir()
        for invocation in range(last_invocation+1):
            path=out/'invocation_programs'/f'invocation{invocation}.ftlpu'
            run([exe('runtime','ftlpu_icu_program_export'),path,out/'runtime_icu_programs'/path.stem,'--compute-imem-segments'],out/(path.stem+'.export.log'),env)
        # All actual C2C pre-execution programs are exported separately; they
        # are not reconstructed from compiler estimates.
        run([exe('runtime','ftlpu_icu_program_export'),out/'invocation_programs'/f'invocation{last_invocation}.ftlpu',
             out/'runtime_icu_programs'/'all_c2c_and_last_consumer','--pre-execution-dir',out/'actual.pre_execution'],
            out/'c2c.export.log',env)
        if produce_global:
            record['executed_global_stores']=export_global_stores(out,exe('runtime','ftlpu_icu_program_export'),
                out/'invocation_programs'/f'invocation{last_invocation}.ftlpu',env)
        if long_cache:
            from deepseek_v41_long_decode_timing import characterize_execution
            record['long_decode_timing']=characterize_execution(out)
        record['status']='passed'
    except Exception as e:record.update(status='failed',error=str(e));raise
    finally:
        record_path=out/('validated_artifacts.json' if a.validate_artifacts else 'summary.json')
        record_path.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({k:record[k] for k in ('status','metrics','timing','error') if k in record},indent=2),flush=True)

if __name__=='__main__':main()
