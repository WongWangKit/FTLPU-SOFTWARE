"""Long-cache continuation probe using captured L20 projected tensors.

Repeated prompt/decode rows are deliberate cache fixtures. They retain their
original RoPE phases and do not represent a 513-token chronological prompt.
"""
import hashlib
import json
import numpy as np

from deepseek_v41_indexer_test import score_reference
from import_deepseek_v41_layer0_qkv import REVISION, pinned_config


def attention_sinks(root, heads, evidence):
    manifest = json.loads((root/'weights/provenance.json').read_text())
    sink = manifest['tensors']['attn_sink']
    path = root/'weights'/sink['file']
    assert manifest['layer']==20 and manifest['revision']==REVISION and sink['name']=='layers.20.attn.attn_sink'
    evidence[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert evidence[str(path.resolve())]==sink['sha256']
    values = np.fromfile(path,'<f4')
    assert values.shape == (heads,)
    return values


def index_fp4_comparison(scores,indexer_inputs,device_selected,q,window,global_kv,local,sinks,keep):
    from deepseek_v41_global_kv_test import official_global_fp4_qdq
    from deepseek_v41_indexer_test import fp4_qdq
    from deepseek_v41_mhc_test import metric
    from deepseek_v41_sparse_attention_reference import sparse_reference

    iq,ik,iw=indexer_inputs
    other_scores=score_reference(fp4_qdq(iq),fp4_qdq(ik),iw)
    rows=np.arange(len(global_kv))
    other=np.sort(np.lexsort((rows,-other_scores[0]))[:keep])
    def context(indices,cache):
        joined=np.concatenate((local,np.asarray(indices)[None,:]+len(window)),axis=1)
        return sparse_reference(q,np.concatenate((window,cache)),joined,sinks)
    return dict(scope='Independent FP4 QDQ reference with identical BF16 main Q, window KV and sinks',
        score=metric(scores,other_scores),selected_rows=keep,
        selected_rows_in_common=int(np.intersect1d(device_selected,other).size),
        bf16_evicted=np.setdiff1d(rows,device_selected).tolist(),fp4_evicted=np.setdiff1d(rows,other).tolist(),
        exact_selected_set=bool(np.array_equal(device_selected,other)),
        context_both_index_and_global_fp4=metric(context(device_selected,global_kv),context(other,official_global_fp4_qdq(global_kv))))


def prepare(results, count, variant=0, projected_inputs=None):
    cfg = json.loads(pinned_config())['text_config']
    layer = 20
    keep, window = cfg['index_topk'], cfg['sliding_window']
    ratio = cfg['compress_ratios'][layer]
    if not keep < count <= 1024 or ratio != 1:
        raise ValueError('Expected a ratio-one L20 cache with index_topk < rows <= 1024')
    assert layer in cfg['index_source_layer_ids'] and layer in cfg['kv_source_layer_ids']
    root = results / 'deepseek_v41_flash_layer20_attention'
    evidence = {}
    sinks = attention_sinks(root, cfg['num_attention_heads'], evidence)
    details = dict(layer=layer, revision=REVISION, source_artifact_sha256=evidence,
        window=window, ratio=ratio, keep=keep, block_size=cfg['candidate_block_size'],
        candidate_block_keep=cfg['candidate_topk_blocks'], active_candidate_blocks=(count+cfg['candidate_block_size']-1)//cfg['candidate_block_size'])
    if projected_inputs:
        from import_hf_decoder_layer import bf16
        manifest_path = projected_inputs/'summary.json'
        manifest = json.loads(manifest_path.read_text())
        assert variant==0 and manifest['status']=='passed' and manifest['revision']==REVISION
        assert manifest['layer']==layer and manifest['position']==count-1
        evidence[str(manifest_path.resolve())] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        def tensor(name,shape):
            path = projected_inputs/(name+'.npy')
            values = np.load(path)
            assert values.shape==shape and np.isfinite(values).all() and np.array_equal(values,bf16(values)), name
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest==manifest['hashes'][name], f'{name} differs from passed producer manifest'
            evidence[str(path.resolve())] = digest
            return values.astype('f4',copy=False)
        d=cfg['head_dim']; ih=cfg['index_n_heads']; iw=cfg['index_head_dim']
        q=tensor('main_q',(1,cfg['num_attention_heads'],d))
        ix=tensor('index_q',(1,ih,iw));ik=tensor('index_k',(count,iw));weights=tensor('index_w',(1,ih))
        ring=tensor('window_kv',(window,d));global_kv=tensor('global_kv',(count,d))
        details.update(projected_inputs=str(projected_inputs.resolve()),query_source_position=count-1,
            distinct_index_keys=int(np.unique(ik,axis=0).shape[0]),
            cache_fixture=manifest['scope'],position_consistent=True)
        return q,ring,global_kv,sinks,score_reference(ix,ik,weights),(ix,ik,weights),details
    b32 = results / 'deepseek_v41_flash_layer20_pre_moe_decode_b32'
    stages = [root/'connected', b32/'step1', b32/'step2']

    def load(folder, name):
        path = folder / ('actual.' + name + '.npy')
        evidence[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
        return np.load(path)

    keys, globals_, windows = [], [], []
    for i, stage in enumerate(stages):
        for part in ('indexer', 'qkv', 'global'):
            summary = json.loads((stage/part/'summary.json').read_text())
            assert summary['status'] == 'passed' and summary['revision'] == REVISION
        keys.append(load(stage/'indexer', 'k_new' if i else 'k').reshape(32, cfg['index_head_dim']))
        globals_.append(load(stage/'global', 'global_kv').reshape(32, cfg['head_dim']))
        windows.append(load(stage/'qkv', 'window_kv').reshape(32, cfg['head_dim']))
    query_row = variant
    last = stages[-1]
    q = load(last/'qkv', 'q').reshape(32,cfg['num_attention_heads'],cfg['head_dim'])[query_row:query_row+1]
    iq = load(last/'indexer','q')[query_row:query_row+1]
    weights = load(last/'indexer','w')[query_row:query_row+1]
    # Distinct logical positions refer to aligned key/value rows. The final
    # row matches the source of this query, including its window and global KV.
    rows = np.arange(count) % sum(map(len, keys))
    rows[-1] = len(keys[0])+len(keys[1])+query_row
    ik = np.concatenate(keys)[rows]
    global_kv = np.concatenate(globals_)[rows]
    ring = np.empty((window,cfg['head_dim']), 'f4')
    latest = np.arange(count-window,count)
    ring[latest % window] = np.concatenate(windows)[rows[latest]]
    score = score_reference(iq,ik,weights)
    assert sinks.shape==(cfg['num_attention_heads'],) and np.isfinite(score).all()
    details.update(history_source_rows=96,query_source_position=33,position_consistent=False,
        distinct_index_keys=int(np.unique(ik,axis=0).shape[0]), query_source_request=query_row,
        cache_fixture='96 actual L20 projected rows (32 prompt positions plus two B32 steps), cycled with original RoPE phases. No sequential long-prompt or cache-append claim.')
    return q,ring,global_kv,sinks,score,(iq,ik,weights),details
