"""Prepare independent layer2 sparse-attention references; never a device result.

Python owns only fixtures/reference math. It does not emit physical addresses,
layout, scheduling or ICU programs. A device runner must supply its own Q/KV.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from deepseek_v41_indexer_test import rotary, topk_reference, check_topk
from deepseek_v41_global_kv_test import official_global_fp4_qdq
from deepseek_v41_mhc_test import metric
from deepseek_v41_qkv_reference import tensor, project_bf16_activation, norm, REVISION
from import_deepseek_v41_sparse_attention import SPECS
from import_deepseek_v41_layer0_qkv import CONFIG_SHA
from import_hf_decoder_layer import bf16, read_bf16


def sparse_reference(q,kv,indices,sinks,scale=None,official_blocks=False):
    """Index-gather semantics, including -1 and one denominator-only sink.

    The FP64 oracle and the FP32/BF16 block64 kernel reference are separate.
    No quantization of Q/KV is performed here: callers supply the policy.
    """
    t,h,d=q.shape
    if kv.ndim!=2 or kv.shape[1]!=d or indices.ndim!=2 or len(indices)!=t or sinks.shape!=(h,):
        raise ValueError('Invalid attention shape')
    if not np.isfinite(indices).all() or not np.array_equal(indices,np.rint(indices)):
        raise ValueError('Indices must be exact finite integers')
    if np.any(indices < -1) or np.any(indices >= len(kv)):
        raise ValueError('Index outside KV table')
    if not all(np.isfinite(a).all() for a in (q,kv,sinks)):
        raise ValueError('Finite attention operands required')
    indices=indices.astype('i8');scale=d**-.5 if scale is None else scale
    result=np.zeros_like(q,dtype='f4' if official_blocks else 'f8')
    for row in range(t):
        if not official_blocks:
            ids=indices[row][indices[row]>=0]
            if not len(ids):continue
            values=kv[ids].astype('f8');scores=q[row].astype('f8')@values.T*scale
            maximum=np.maximum(scores.max(-1),sinks)
            exps=np.exp(scores-maximum[:,None]);den=exps.sum(-1)+np.exp(sinks-maximum)
            result[row]=(exps@values)/den[:,None]
            continue
        maximum=np.full(h,-1e30,dtype='f4');den=np.zeros(h,dtype='f4');acc=np.zeros((h,d),dtype='f4')
        for first in range(0,indices.shape[1],64):
            ids=indices[row,first:first+64];valid=ids>=0
            values=np.zeros((len(ids),d),dtype='f4');values[valid]=kv[ids[valid]]
            scores=(q[row]@values.T)*np.float32(scale);scores[:,~valid]=-np.inf
            new_max=np.maximum(maximum,scores.max(-1));rescale=np.exp(maximum-new_max)
            exps=np.exp(scores-new_max[:,None])
            den=den*rescale+exps.sum(-1,dtype='f4')
            acc=acc*rescale[:,None]+bf16(exps)@values
            maximum=new_max
        # All-invalid queries are zero, also avoiding overflow in the sink term.
        if np.any(indices[row]>=0):
            with np.errstate(over='ignore'):
                den+=np.exp(sinks-maximum)
            result[row]=bf16(acc/den[:,None])
    return result


def window_indices(tokens,start=0,window=128):
    """Logical positions only. C++ owns conversion to transport addresses."""
    result=np.full((tokens,window),-1,dtype='i8')
    for t in range(tokens):
        end=start+t+1;begin=max(0,end-window)
        result[t,:end-begin]=np.arange(begin,end)
    return result


def semantic_checks():
    rng=np.random.default_rng(411201)
    q=bf16(rng.normal(size=(2,2,32)).astype('f4'))
    kv=bf16(rng.normal(size=(17,32)).astype('f4'));sinks=np.array([.5,-.25],dtype='f4')
    scores=rng.normal(size=(2,17)).astype('f4')
    ids=topk_reference(scores,6,40,2,0);check_topk(ids,scores,6,40,2,0)
    picked=sparse_reference(q,kv,ids,sinks)
    # Independent dense equation on the exact selected subset for each query.
    for row in range(2):
        values=kv[ids[row].astype('i8')].astype('f8')
        logits=q[row].astype('f8')@values.T/np.sqrt(32)
        joined=np.concatenate((logits,sinks[:,None]),axis=-1)
        probs=np.exp(joined-joined.max(-1,keepdims=True));probs/=probs.sum(-1,keepdims=True)
        np.testing.assert_allclose(picked[row],probs[:,:-1]@values,rtol=1e-12,atol=1e-12)
    full=sparse_reference(q,kv,np.tile(np.arange(17),(2,1)),sinks)
    effect=metric(picked,full)['relative_l2'];assert effect>.05
    for blocked in (False,True):
        assert not sparse_reference(q,kv,np.full((2,8),-1),sinks,official_blocks=blocked).any()
    rejected=0
    for bad in (np.full((2,2),17.),np.full((2,2),-2.),np.full((2,2),.5),np.full((2,2),np.nan)):
        try:sparse_reference(q,kv,bad,sinks)
        except ValueError:rejected+=1
    assert rejected==4
    return dict(passed=True,nontrivial_selection='17 candidates -> 6',selection_effect=effect,
        dense_selected_subset_equivalence=True,all_invalid_returns_zero=True,rejected_bad_indices=rejected)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('weights','indexer','global-kv','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    record=dict(status='reference_preparing',device_executed=False,scope='layer2 seq32 main Q/Window KV projection, RoPE and sparse core reference only; no output projection, mHC or FFN',command=[sys.executable,*sys.argv],semantic_checks=semantic_checks())
    try:
        im=json.loads((a.indexer/'summary.json').read_text());gm=json.loads((a.global_kv/'summary.json').read_text())
        assert im['status']==gm['status']=='passed' and im['revision']==gm['revision']==REVISION
        assert im['tokens']==gm['tokens']==32 and gm['start_pos']==0
        assert sha(a.indexer/'x.bin')==sha(a.global_kv/'x.bin'),'Upstream branches must describe the same X'
        meta=json.loads((a.weights/'provenance.json').read_text())
        layer=meta['layer']
        assert meta['revision']==REVISION and gm['layer']==layer
        assert im.get('layer',2)==layer  # original L2 fixture predates the explicit layer field
        record.update(layer=layer,scope=f'L{layer} S32 main Q/Window KV and sparse attention core reference')
        weights={}
        for n,(suffix,dtype,shape) in SPECS.items():
            role=n if n in meta['tensors'] else 'attn_'+n
            item=meta['tensors'][role];assert item['name']==f'layers.{layer}.attn.'+suffix
            if dtype=='F32':
                assert item['shape']==shape and item['dtype']==dtype and sha(a.weights/item['file'])==item['sha256']
                weights[n]=np.fromfile(a.weights/item['file'],'<f4').reshape(shape)
            else:weights[n]=tensor(a.weights,meta,role,dtype,tuple(shape))
        cfgfile=Path(__file__).resolve().parents[2]/'results/deepseek_v41_flash_assessment/official_config.json'
        assert sha(cfgfile)==CONFIG_SHA
        cfg=json.loads(cfgfile.read_text())['text_config'];yarn=cfg['rope_scaling']
        assert cfg['compress_ratios'][layer]==2 and layer in cfg['kv_source_layer_ids'] and layer in cfg['index_source_layer_ids']
        rope_options=dict(theta=cfg['compress_rope_theta'],original=yarn['original_max_position_embeddings'],factor=yarn['factor'],beta_fast=yarn['beta_fast'],beta_slow=yarn['beta_slow'])
        x=read_bf16(a.global_kv/'x.bin',(32,5120))
        print('reference: Q_A/norm',flush=True)
        qr=norm(project_bf16_activation(x,weights['wq_a'],weights['wq_a_scale']),weights['q_norm'],1e-20)
        print('reference: main Q_B (64 heads)',flush=True)
        q=rotary(project_bf16_activation(qr,weights['wq_b'],weights['wq_b_scale']).reshape(32,64,512),np.arange(32),**rope_options)
        print('reference: Window KV',flush=True)
        window=rotary(norm(project_bf16_activation(x,weights['wkv'],weights['wkv_scale']),weights['kv_norm'],1e-20),np.arange(32),**rope_options)
        global_kv=np.load(a.global_kv/'actual.global_kv.npy');assert global_kv.shape==(16,512)
        indices=np.load(a.indexer/'actual.indices.npy');scores=np.load(a.indexer/'actual.scores.npy')
        check_topk(indices,scores,512,0,2,32)
        combined=np.concatenate((window_indices(32),indices.astype('i8')),axis=1)
        kv=np.concatenate((window,global_kv));sinks=weights['attn_sink']
        ideal=sparse_reference(q,kv,combined,sinks)
        blocked=sparse_reference(q,kv,combined,sinks,official_blocks=True)
        fp4kv=np.concatenate((window,official_global_fp4_qdq(global_kv)))
        fp4=sparse_reference(q,fp4kv,combined,sinks,official_blocks=True)
        for name,value in dict(q_reference=q,window_kv_reference=window,global_kv_device=global_kv,
            indices_device=indices,combined_logical_indices=combined,sinks=sinks,context_fp64_reference=ideal,
            context_block64_reference=blocked,context_global_fp4_reference=fp4).items():np.save(out/(name+'.npy'),value)
        record.update(status='reference_ready',revision=REVISION,shape=dict(tokens=32,query_heads=64,head_dim=512,window_rows=32,global_rows=16,topk=512),
            input_sha256=sha(a.global_kv/'x.bin'),weights_provenance_sha256=sha(a.weights/'provenance.json'),rope=rope_options,
            precision='FP8 official weight bytes/scales -> BF16; BF16 activations; BF16 Window/Global KV; FP32 accumulation; no activation FP8 or cache FP4 QDQ',
            upstream_sources={'indexer':str(a.indexer),'global_kv':str(a.global_kv)},
            reference_rounding_effect=metric(blocked,ideal),global_fp4_context_difference=metric(blocked,fp4),
            no_dynamic_pruning_at_seq32=True,limitations=['CPU reference only; no new device pipeline/program generated','Seq32 C16 <= K512 selects every causally visible global row','Main Q/Window KV are reference-generated, not device outputs','Compressor/Indexer sources are device outputs from earlier separate tests','Output projections, inverse output RoPE, mHC and FFN excluded'])
    except Exception as e:record.update(status='failed',error=str(e));raise
    finally:
        (out/'reference_summary.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record,indent=2),flush=True)

if __name__=='__main__':main()
