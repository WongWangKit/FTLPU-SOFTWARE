"""Real raw-macro online-softmax attention with tail tiles and GQA isolation."""
import argparse
import json
from itertools import islice
from pathlib import Path
import sys
import numpy as np
from activation_batch_matmul_test import LogicalGraph, bf16, compile_graph, run
from attention_graph import flash_attention


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--case',choices=('negative','gqa','causal','query_tiles','causal_offset','single_tile','wide_reduction','flattened_q','odd_reduction','single_key','masked_singleton_tail','prefill_streaming','paired_head_tiles','paired_query_ingress'),default='negative')
    a=p.parse_args(); rng=np.random.default_rng(5731)
    batch,qt,kt,qh,kh,dim,dv,causal,position = {
        'negative':(1,1,33,2,1,32,32,False,0),
        'gqa':(3,1,65,4,2,32,64,False,0),
        'causal':(1,3,35,4,2,32,32,True,32),
        'query_tiles':(1,17,49,4,2,32,32,True,32),
        # The second KV tile is entirely masked for the first query row,
        # while later rows must still consume it and rescale correctly.
        'causal_offset':(1,3,35,4,2,32,32,True,31),
        # With no online merge the final normalization reads MXM's segmented
        # FP32 output directly (64+32 value channels and a partial query tile).
        'single_tile':(1,2,17,2,1,32,96,True,15),
        # Four reduction tiles reuse the same prepared Q across two KV blocks;
        # the second block has 15 live keys, and PV spans two output tiles.
        'wide_reduction':(1,3,47,8,2,128,128,False,0),
        # GLM-shaped Q arrives as one flattened external row. Its logical
        # reshape creates producer references, not a native [head, D] home.
        'flattened_q':(1,1,33,32,2,128,128,True,32),
        # Three K chunks end the alternating accumulator on the opposite
        # side from D=128; V also has a final 32-channel output tile.
        'odd_reduction':(1,2,37,6,2,96,96,False,0),
        'single_key':(1,2,1,6,3,64,96,False,0),
        'masked_singleton_tail':(1,2,33,4,2,64,96,True,31),
        # Two full P tiles use VXM->SXM fusion, then a singleton tail keeps
        # its existing outer-product path. Multiple queries, batches and GQA
        # groups expose wrong transpose order or shared online m/l/U state.
        'prefill_streaming':(2,33,65,4,2,64,96,True,32),
        # Two requests already form a pair. For the third, the two sides
        # own different heads of the same token on either side of a KV cutoff.
        'paired_head_tiles':(3,2,33,64,1,32,32,True,31),
        # Two request pairs, two head tiles per request and three K32 waves
        # distinguish the source request, row offset and column stride.
        'paired_query_ingress':(4,1,35,64,1,96,64,False,0),
    }[a.case]
    random=lambda shape:bf16(rng.normal(0,.4,shape).astype('f4'))
    q=random((batch,qt,qh,dim)); k=random((batch,kt,kh,dim)); v=random((batch,kt,kh,dv))
    if a.case=='negative':
        # All logits negative; the second KV tile changes the running maximum.
        # A zero-seeded max with underflow would silently produce NaNs/zeros.
        q.fill(-4); k.fill(4); k[:,32:]=bf16(np.full_like(k[:,32:],3.5))
    if a.case=='single_key':
        # The only probability is one for every query. Different head and
        # channel values expose erroneous broadcasts across GQA groups.
        v=bf16(v*np.linspace(.125,16,dv,dtype='f4'))
    if a.case=='masked_singleton_tail':
        # The last key is masked for query 0. For query 1 its score is
        # roughly -40, -1, +3 or +40 across heads, so its contribution
        # ranges from negligible to dominant and shares no row coefficient.
        k[:,:32]=0; k[:,32:]=1
        q=bf16(.05*q+np.array([-5,-.125,.375,5],dtype='f4')[None,None,:,None])
    graph=LogicalGraph()
    query=q
    if a.case=='flattened_q':
        flat=q.reshape(batch*qt,qh*dim)
        ty=graph.type(flat.shape,'bf16')
        source=f'''module {{ func.func @stage(%q: {ty}) -> {ty} {{
          %o = ftlpu.kernel.reshape %q : ({ty}) -> {ty}
          return %o : {ty}
        }} }}'''
        query=graph.run('flattened_query_input',source,[(flat,'bf16')],[(flat.shape,'bf16')])[0].reshape(q.shape)
    output=flash_attention(graph,'attention',query,k,v,causal=causal,query_position=position)
    folder=a.output_dir.resolve()
    exe,env,binary=compile_graph(graph,[output.reshape(batch*qt,qh*dv)],folder,
        a.build_dir.resolve(),a.target_config.resolve(),fp32_spills=True)
    run([exe('runtime','compiled_stage_file_runner'),binary,folder/'inputs.txt',folder/'actual',folder/'runtime.pipeline.csv'],folder/'execution.log',env)
    run([exe('runtime','ftlpu_icu_program_export'),folder/'actual.runtime.ftlpu',folder/'icu_programs',
         '--pre-execution-dir',folder/'actual.pre_execution'],folder/'export.log',env)
    keys=np.repeat(k,qh//kh,axis=2); values=np.repeat(v,qh//kh,axis=2)
    score=np.einsum('bqhd,bkhd->bhqk',q.astype('f8'),keys)/np.sqrt(dim)
    if causal:
        score=np.where(np.arange(kt)[None,None,None,:]<=position+np.arange(qt)[None,None,:,None],score,-np.inf)
    probability=np.exp(score-score.max(-1,keepdims=True)); probability/=probability.sum(-1,keepdims=True)
    expected=np.einsum('bhqk,bkhd->bqhd',probability,values)
    actual=(np.fromfile(folder/'actual.0.bin','<u2').astype('u4')<<16).view('f4').reshape(expected.shape)
    relative=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
    assert np.isfinite(actual).all() and relative<.03,(a.case,relative)
    if a.case=='single_key':
        # With one valid finite key the output is the original BF16 V.
        assert np.array_equal(actual,np.broadcast_to(values,actual.shape))
    record=dict(status='passed',case=a.case,relative_l2=relative,shape=dict(batch=batch,q=qt,kv=kt,qh=qh,kh=kh,d=dim,dv=dv),
        precision='BF16 Q/K/V, QK score, scaled score and P; FP32 matmul accumulation and online m/l/U',icu_encoding='raw-macro')
    if a.case=='paired_query_ingress':
        nodes=json.loads((folder/'graph_plan.json').read_text())['nodes']
        pairs=[n for n in nodes if '.query_pair' in n['name']]
        scores=[n for n in nodes if '.kqt.batch' in n['name'] and n.get('access_plans')]
        assert len(pairs)==batch//2 and len(scores)==batch//2*(qh//32)*((kt+31)//32)
        assert all(any(plan['decision']=='direct_mxm_weight_columns' and
                       plan['source_node'] in {n['node'] for n in pairs} for plan in score['access_plans'])
                   for score in scores)
        errors=np.linalg.norm(actual-expected,axis=-1)/np.linalg.norm(expected,axis=-1)
        record['worst_head_relative_l2']=float(errors.max())
        assert errors.max()<.03
    if a.case=='paired_head_tiles':
        plan=json.loads((folder/'graph_plan.json').read_text())
        names={n['name'] for n in plan['nodes']}
        for group,starts in [(0,[0,32,64,96]),(2,[0,64])]:
            executed=[r for r in range(0,qt*qh,32)
                      if any(f'.group{group}.q{r}.kv0.kqt' in name for name in names)]
            assert executed==starts,(group,executed)
        head_errors=np.linalg.norm(actual-expected,axis=-1)/np.linalg.norm(expected,axis=-1)
        record['worst_head_relative_l2']=float(head_errors.max())
        assert head_errors.max()<.03
    if a.case=='wide_reduction':
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
        from analyze_runtime_pipeline import trace_series
        plan=json.loads((folder/'graph_plan.json').read_text())
        scores=[node for node in plan['nodes'] if '.kqt.batch' in node['name'] and 'access_plans' in node]
        assert scores and all(any(x['decision']=='direct_mxm_weight_columns' for x in node['access_plans'])
                              for node in scores), 'Q tiles must supply IW directly'
        # The first GEMM is KQ. Check the executed K32 waves on both sides,
        # including holes hidden inside a compressed viewer record.
        tracks=trace_series(folder/'runtime.pipeline.csv')
        target=json.loads(a.target_config.read_text())
        period=max(32,target.get('throughput',{}).get('mxm0_accumulator_latency',32))
        for side in ('E','W'):
            spans=tracks[f'MXM.{side}0.Compute']
            cycles=list(islice((c for lo,hi in spans for c in range(lo,hi)),dim))
            expected_cycles=[spans[0][0]+i//32*period+i%32 for i in range(dim)]
            assert cycles==expected_cycles, f'{side} has gaps between K32 waves'
        record['score_k32_launch_interval']=period
    if a.case=='prefill_streaming':
        plan=json.loads((folder/'graph_plan.json').read_text())
        def count_fused(value):
            if isinstance(value,dict):
                return int(value.get('vxm_sxm_direct_transpose') is True)+sum(map(count_fused,value.values()))
            return sum(map(count_fused,value)) if isinstance(value,list) else 0
        record['streamed_probability_tiles']=count_fused(plan)
        assert record['streamed_probability_tiles']>0, 'P transpose did not fuse with its BF16 producer'
        schedule=(folder/'decoder_layer.schedule.mlir').read_text()
        record['native_row_scale_count']=schedule.count('vector.native_row_scale')
        assert record['native_row_scale_count']>0, 'planar PV normalization was repacked'
    (folder/'summary.json').write_text(json.dumps(record,indent=2));print(record)


if __name__=='__main__': main()
