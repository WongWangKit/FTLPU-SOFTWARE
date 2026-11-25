"""Compare a staged layer2 chain with a reference from its original four streams."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from deepseek_v41_layer2_pre_moe_test import inverse_rotary
from deepseek_v41_mhc_test import reference as mixes, expand, collapse, metric
from deepseek_v41_compressor_test import reference as compress
from deepseek_v41_indexer_test import rotary
from deepseek_v41_sparse_attention_reference import sparse_reference, window_indices
from deepseek_v41_qkv_reference import project_bf16_activation, project_grouped_bf16_activation, norm
from import_hf_decoder_layer import read_bf16, bf16


def reference(entry, weights, model_config=None, extra_weights=None, engram=None, owner_inputs=None):
    manifest=json.loads((weights/'provenance.json').read_text())
    tensors={key:(weights,item) for key,item in manifest['tensors'].items()}
    for prefix,folder in (extra_weights or {}).items():
        src=json.loads((folder/'provenance.json').read_text())
        assert (src['layer'],src['revision'])==(manifest['layer'],manifest['revision'])
        tensors.update({prefix+key:(folder,item) for key,item in src['tensors'].items()})
    def weight(name):
        folder,item = tensors[name]
        path = folder/item['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
        if item['dtype'] == 'BF16':
            return read_bf16(path, item['shape'])
        return np.fromfile(path, '<f4' if item['dtype']=='F32' else 'u1').reshape(item['shape'])

    def linear(x, role, groups=1):
        w, scale = weight('attn_'+role), weight('attn_'+role+'_scale')
        if groups == 1:
            return project_bf16_activation(x, w, scale)
        return project_grouped_bf16_activation(x, w, scale, groups)

    x = (np.load(engram/'expected.npy', allow_pickle=False) if engram is not None
         else read_bf16(entry/'x.bin',(32,4,5120)))
    incoming = read_bf16(entry/'incoming_pre.bin',(32,4))
    pre, post, comb, _ = mixes(x, *(weight('hc_attn_'+r) for r in ('fn','scale','base')))
    normalized = norm(collapse(x,incoming),weight('attn_norm'),1e-20)
    config_path=model_config or entry.parent/'deepseek_v41_flash_assessment/official_config.json'
    config = json.loads(config_path.read_text())['text_config']
    ratio=config['compress_ratios'][manifest['layer']]
    assert ratio in (1,2)
    yarn = config['rope_scaling']
    rope = dict(theta=config['compress_rope_theta'], original=yarn['original_max_position_embeddings'],
                factor=yarn['factor'], beta_fast=yarn['beta_fast'], beta_slow=yarn['beta_slow'])
    positions = np.arange(32)
    qr = norm(linear(normalized,'wq_a'),weight('attn_q_norm'),1e-20)
    query = rotary(linear(qr,'wq_b').reshape(32,64,512),positions,**rope)
    window = rotary(norm(linear(normalized,'wkv'),weight('attn_kv_norm'),1e-20),positions,**rope)
    if owner_inputs is not None:
        # The reuse layer consumes the owner's published state. Its reference
        # reads the independent owner golden, never the device context.
        global_kv = np.load(owner_inputs[0]/'global_kv.expected.npy',allow_pickle=False)
    elif ratio==1:
        latent=norm(bf16(normalized@weight('comp_wkv').T),weight('comp_norm'),config['rms_norm_eps'])
    else:
        latent=compress(normalized, *(weight('comp_'+r) for r in ('wkv','wgate','norm')))['latent']
    if owner_inputs is None:
        global_kv = rotary(latent,positions[::ratio],**rope)
    # Every visible compressed row fits official K512 for a cold 32-token prompt.
    rows=len(global_kv)
    indices = np.broadcast_to(32+np.arange(rows),(32,rows)).copy()
    indices[np.arange(rows)[None,:] >= ((positions+1)//ratio)[:,None]] = -1
    context = bf16(sparse_reference(query,np.concatenate([window,global_kv]),
                   np.concatenate([window_indices(32),indices],axis=1),weight('attn_attn_sink')).astype('f4'))
    rotated = inverse_rotary(context,positions,**rope).reshape(32,32768)
    residual = expand(linear(linear(rotated,'wo_a',8),'wo_b'),x,post,comb)
    final = norm(collapse(residual,pre),weight('ffn_norm'),1e-20)
    fpre,fpost,fcomb,_ = mixes(residual,*(weight('hc_ffn_'+r) for r in ('fn','scale','base')))
    index_key = None
    if owner_inputs is None:
        index_key = bf16(latent @ weight('idx_wk').T)
        index_key = rotary(norm(index_key,weight('idx_k_norm'),1e-20),positions[::ratio],**rope)
    return dict(moe_input=final, attention_residual=residual, ffn_pre=fpre, ffn_post=fpost, ffn_comb=fcomb,
                index_key=index_key, global_kv=global_kv, window_kv=window, indices=indices, normalized=normalized)


def accept(root, entry, weights, model_config=None, extra_weights=None, engram=None, owner_inputs=None):
    expected = reference(entry,weights,model_config,extra_weights,engram,owner_inputs)
    indices = expected['indices']
    stages = ('norm','qkv','core','tail') if owner_inputs is not None else ('norm','global','indexer','qkv','core','tail')
    folders = dict(entry=entry, **{s:root/s for s in stages})
    if engram is not None:
        folders = {'engram':engram, **folders}
        engram_output = read_bf16(engram/'actual.0.bin',(4*5120,32)).T.reshape(32,4,5120)
        np.testing.assert_array_equal(read_bf16(entry/'x.bin',engram_output.shape), engram_output)
    summaries = {s:json.loads((d/'summary.json').read_text()) for s,d in folders.items()}
    assert all(s['status']=='passed' for s in summaries.values())
    core_mode = summaries['core'].get('selection_mode', 'device_topk')
    selected = 'linked.indices.npy' if core_mode == 'static_causal_ranges' else 'actual.indices.npy'
    np.testing.assert_array_equal(indices,np.load(root/'core'/selected))
    assert all(s['raw_macro'] and int(s['runtime']['host_operations']) == 0 for s in summaries.values())
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    global_run,index_run = owner_inputs or (root/'global',root/'indexer')
    if owner_inputs is None:
        assert sha(global_run/'x.bin') == sha(index_run/'x.bin') == sha(root/'qkv/x.bin')
        indexer=summaries['indexer']
        assert indexer.get('key_input_sha256',indexer.get('compressor_input_sha256')) == sha(global_run/'actual.latent.npy')
    else:
        core=summaries['core']
        assert core['global_kv_owner']==core['index_owner']==2 and core['layer']==3
        for file in (global_run/'actual.global_kv.npy',index_run/'actual.indices.npy',root/'qkv/actual.q.npy',root/'qkv/actual.window_kv.npy'):
            assert any(Path(path).resolve()==file.resolve() and value==sha(file)
                       for path,value in core['device_fixture_sha256'].items()),file
    assert summaries['tail']['context_sha256'] == sha(root/'core/actual.context.npy')
    np.testing.assert_array_equal(read_bf16(root/'qkv/x.bin',expected['normalized'].shape),
                                  np.load(root/'norm/actual.normalized.npy'))
    np.testing.assert_array_equal(np.load(root/'residual.npy'),read_bf16(entry/'x.bin',(32,4,5120)))
    np.testing.assert_array_equal(np.load(index_run/'actual.indices.npy'),indices)
    metrics = {}
    for name in ('moe_input','attention_residual','ffn_pre','ffn_post','ffn_comb'):
        gold = expected[name]
        i = list(summaries['tail']['outputs']).index(name)
        observed = read_bf16(root/'tail'/f'actual.{i}.bin',(gold.size//32,32)).T.reshape(gold.shape)
        metrics[name] = metric(observed,gold)
    metrics['window_kv'] = metric(np.load(root/'qkv/actual.window_kv.npy'),expected['window_kv'])
    count=len(expected['global_kv'])
    metrics['global_kv'] = metric(np.load(global_run/'actual.cache.npy')[:count],expected['global_kv'])
    if owner_inputs is None:
        metrics['index_key'] = metric(np.load(index_run/'actual.k.npy').reshape(count,128),expected['index_key'])
    assert all(m['finite'] and m['relative_l2'] < .01 and m['cosine'] > .9999 for m in metrics.values()), metrics
    offset = 0
    intervals = {}
    with (root/'runtime.pipeline.csv').open('w',newline='') as dest:
        for stage,folder in folders.items():
            with (folder/'runtime.pipeline.csv').open(newline='') as src:
                reader = csv.DictReader(src)
                if not offset:
                    writer = csv.DictWriter(dest,fieldnames=reader.fieldnames)
                    writer.writeheader()
                for row in reader:
                    for key in ('start','end'):
                        row[key] = int(row[key])+offset
                    row['detail'] = stage+' '+row['detail']
                    writer.writerow(row)
            end = offset+summaries[stage]['timing']['trace_end_exclusive']
            intervals[stage] = [offset,end]
            offset = end
    report = dict(status='passed',scope='Sequential raw-macro programs with external file handoffs, cold seq32',
                  input='Four BF16 residual streams and incoming_pre from the recorded entry fixture',layer=summaries['entry']['layer'],
                  output_shape=[32,5120],stage_bounds='half-open cycles, traces placed in execution order',
                  attention_kv_selection=core_mode,
                  indexer_scope='Independent score, index and persistent key diagnostics are included in the Indexer stage',
                  timing_scope='Includes stage ingress and diagnostic readbacks. Host address planning and file IO are outside the simulated cycles.',
                  limits=dict(relative_l2=.01,cosine=.9999),
                  metrics=metrics,stage_intervals=intervals,timing=dict(trace_end_exclusive=offset),
                  timings={s:r['timing'] for s,r in summaries.items()},
                  icu={s:str(d/'runtime_icu_programs') for s,d in folders.items()})
    if owner_inputs is not None:
        report['indexer_scope']='L2 publishes KV and indices, checked by file digest. L3 timing includes only its consumer stages.'
        report['owner_sources']=[str(f) for f in owner_inputs]
    if engram is not None:
        report['input'] = 'Engram token fixture and four BF16 residual streams, with recorded incoming_pre for attention mHC'
        report['engram_handoff'] = 'Actual BF16 Engram residual verified bit-for-bit at mHC input; end-to-end metrics start from the independent Engram reference.'
    (root/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(metrics),flush=True)


if __name__ == '__main__':
    results=Path('results').resolve()
    package=results/'deepseek_v41_flash_layer2_pre_moe_prefill'
    accept(package/'connected',results/'deepseek_v41_flash_layer2_mhc_entry_prefill',package/'weights_combined')
