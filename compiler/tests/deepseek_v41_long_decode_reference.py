"""Independent L20 B1 long-decode oracle starting at the periodic BF16 RMSNorm output."""
import hashlib
import json
from pathlib import Path

import numpy as np

from deepseek_v41_decoder_batch_attention import rotary_options
from deepseek_v41_indexer_test import rotary, score_reference, topk_reference
from deepseek_v41_mhc_test import metric
from deepseek_v41_qkv_reference import norm, project_bf16_activation, tensor
from deepseek_v41_sparse_attention_reference import sparse_reference
from import_deepseek_v41_indexer import SPECS as INDEX_WEIGHTS
from import_deepseek_v41_layer0_qkv import REVISION, pinned_config
from import_deepseek_v41_sparse_attention import SPECS as ATTENTION_WEIGHTS
from import_hf_decoder_layer import bf16, read_bf16


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def weights(folder, specs, expected_manifest):
    path = folder/'provenance.json'
    meta = json.loads(path.read_bytes())
    if sha(path) != expected_manifest or meta['revision'] != REVISION or meta['layer'] != 20:
        raise ValueError(f'Unverified L20 checkpoint weights in {folder}')
    values = {}
    for name, (suffix, dtype, shape) in specs.items():
        item = meta['tensors'][name]
        assert item['name'] == 'layers.20.attn.' + suffix
        if dtype == 'F32':
            data = folder/item['file']
            assert item['dtype'] == dtype and item['shape'] == shape and sha(data) == item['sha256']
            values[name] = np.fromfile(data, '<f4').reshape(shape)
        else:
            values[name] = tensor(folder, meta, name, dtype, tuple(shape))
    return values


def periodic_reference(projected_inputs, results):
    """Recompute all operands, indices and context independently of projected device outputs."""
    fixture = json.loads((Path(projected_inputs)/'summary.json').read_bytes())
    if fixture['status'] != 'passed' or fixture['layer'] != 20 or fixture['revision'] != REVISION:
        raise ValueError('Expected an accepted L20 position-aligned fixture')
    source = Path(fixture['source'])
    period, position = fixture['period'], fixture['position']
    config = json.loads(pinned_config())['text_config']
    window = config['sliding_window']
    keep = config['index_topk']
    if period != 32 or position < max(window-1, keep) or config['compress_ratios'][20] != 1:
        raise ValueError('Expected a repeating S32 source with a full window and active global TopK')
    input_path = source/'global/x.bin'
    input_hash = sha(input_path)
    x = read_bf16(input_path, (period, config['hidden_size']))
    manifests = {}
    for role in ('global', 'qkv', 'indexer'):
        path = source/role/'summary.json'
        stage = json.loads(path.read_bytes())
        if (sha(path) != fixture['source_sha256'][role] or stage['status'] != 'passed'
                or stage['revision'] != REVISION or stage['layer'] != 20 or stage['tokens'] != period
                or stage['position'] != 0 or sha(source/role/'x.bin') != input_hash):
            raise ValueError(f'Inconsistent stage or normalized input for {role}')
        if role == 'global' and hashlib.sha256(x.tobytes()).hexdigest() != stage['normalized_prefix_sha256']:
            raise ValueError('L20 normalized prefix differs from its recorded hash')
        if role == 'indexer' and 'weight_manifest' not in stage:
            # Earlier indexer runs recorded the exact input binaries and weight directory.
            command = stage['command']
            folder = Path(command[command.index('--weights')+1])
            if not folder.is_absolute():
                folder = Path(__file__).resolve().parents[2]/folder
            manifest = folder/'provenance.json'
            for name, item in json.loads(manifest.read_bytes())['tensors'].items():
                if sha(source/role/(name+'.bin')) != item['sha256']:
                    raise ValueError(f'Archived indexer binding differs from checkpoint: {name}')
            manifests[role] = sha(manifest)
        else:
            manifests[role] = stage['weight_manifest']

    depth = config['head_dim']
    results = Path(results)
    main = weights(results/'deepseek_v41_flash_layer20_attention/weights', ATTENTION_WEIGHTS, manifests['qkv'])
    index = weights(results/'deepseek_v41_flash_layer20_indexer/weights', INDEX_WEIGHTS, manifests['indexer'])
    global_w = weights(results/'deepseek_v41_flash_layer20_global_kv/weights', {
        'wkv': ('compressor.wkv.weight', 'BF16', (depth, config['hidden_size'])),
        'norm': ('compressor.norm.weight', 'BF16', (depth,))}, manifests['global'])
    # Main Q and Index Q share the exact checkpoint A projection and normalization.
    for name in ('wq_a', 'wq_a_scale', 'q_norm'):
        np.testing.assert_array_equal(main[name], index[name])
    eps = config['rms_norm_eps']
    current = x[[position % period]]
    def project(value, pack, role):
        return project_bf16_activation(value, pack[role], pack[role+'_scale'])
    low_rank = norm(project(current, main, 'wq_a'), main['q_norm'], eps)
    options = rotary_options(config)
    def query(pack, heads, width):
        unrotated = project(low_rank, pack, 'wq_b').reshape(1, heads, width)
        return rotary(unrotated, [position], **options)
    main_q = query(main, config['num_attention_heads'], depth)
    index_q = query(index, config['index_n_heads'], config['index_head_dim'])
    index_w = bf16(current @ index['weights_proj'].T)
    latent = norm(bf16(x @ global_w['wkv'].T), global_w['norm'], eps)
    index_base = norm(bf16(latent @ index['wk'].T), index['k_norm'], eps)
    window_base = norm(project(x, main, 'wkv'), main['kv_norm'], eps)

    positions = np.arange(position+1)
    global_kv = rotary(latent[positions % period], positions, **options)
    index_k = rotary(index_base[positions % period], positions, **options)
    live = positions[-window:]
    ring = np.empty((window, depth), dtype='f4')
    ring[live % window] = rotary(window_base[live % period], live, **options)
    scores = score_reference(index_q, index_k, index_w)
    indices = topk_reference(scores, keep, position, 1, window)
    joined = np.concatenate(((live % window)[None,:], indices.astype('i8')), axis=1)
    context = sparse_reference(main_q, np.concatenate((ring, global_kv)), joined, main['attn_sink'])
    return dict(query=main_q, window_ring=ring, global_kv=global_kv, index_q=index_q, index_k=index_k,
                index_w=index_w, scores=scores, indices=indices, context=context,
                provenance=dict(source=str(input_path.resolve()), bf16_file_sha256=input_hash,
                    revision=REVISION, weight_manifest_sha256=manifests, input_period=period,
                    position=position, scope='L20 normalized periodic input through selected-cache FP64 attention context'))


def check_periodic_reference(reference, *, query, window_ring, global_kv, index_q, index_k, index_w,
                             scores, indices, context, scores_source='CPU score from device Index Q/K/W'):
    """Check every reference boundary and the exact device-issued row set with fixed limits."""
    limits = dict(relative_l2=.01, cosine=.9999)
    metrics = {}
    for name, observed in dict(query=query, window_ring=window_ring, global_kv=global_kv, index_q=index_q,
            index_k=index_k, index_w=index_w, scores=scores, context=context).items():
        gold = reference[name]
        if np.shape(observed) != gold.shape:
            raise ValueError(f'{name} shape {np.shape(observed)} differs from {gold.shape}')
        metrics[name] = metric(observed, gold)
    exact = np.array_equal(indices, reference['indices'])
    report = dict(limits=limits, metrics=metrics, topk_rows=int(reference['indices'].size),
                  exact_topk=exact, scores_source=scores_source, provenance=reference['provenance'],
                  max_relative_l2=max(m['relative_l2'] for m in metrics.values()),
                  max_abs=max(m['max_abs'] for m in metrics.values()))
    if not exact or not all(m['finite'] and m['relative_l2'] < limits['relative_l2']
                            and m['cosine'] > limits['cosine'] for m in metrics.values()):
        raise ValueError(report)
    return report
