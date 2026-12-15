"""Shared logical SWA graph and independent references for DeepSeek encoder layers."""
import json

import numpy as np

from deepseek_v41_qkv_reference import rope
from deepseek_v41_swa_core_test import reference as swa_reference
from deepseek_v41_mhc_test import metric
from import_hf_decoder_layer import read_bf16


def load_cache(seed_dir, layer):
    seed = json.loads((seed_dir / 'summary.json').read_text())
    if seed['status'] != 'passed' or seed['layer'] != layer or not seed.get('raw_macro'):
        raise ValueError(f'Expected verified layer {layer} raw-macro device state at {seed_dir}')
    names = list(seed['outputs'])
    if seed.get('batch') == 32 and seed.get('q_len') == 1:
        position = seed['next_position']
        cache = read_bf16(seed_dir / f"actual.{names.index('updated_cache')}.bin",
                          (min(position, 128), 32, 512))
    elif seed.get('sequence') == 32 and seed.get('batch', 1) == 1:
        position = 32
        words = read_bf16(seed_dir / f"actual.{names.index('kv_state')}.bin", (512, position)).T
        cache = np.repeat(words[:, None, :], 32, axis=1)
    else:
        raise ValueError('Expected S32 seed or a B32 single-token device cache')
    return position, cache


def build_swa(model, qb, kn, parameter, gold, prior=None, position=0):
    t = len(qb)
    decode = prior is not None
    rotary_args = dict(position=position,position_stride=0) if decode else {}
    qr = model.rotary('q_rope', model.reshape('q_heads', 'q_b', (t, 64, 512)), 64, **rotary_args)
    kr = model.rotary('kv_rope', model.reshape('kv_head', 'kv_norm', (t, 1, 512)), 1, **rotary_args)
    def rotate_ref(data,inverse=False):
        if decode:
            return np.concatenate([rope(row[None],64,10000,inverse=inverse,position=position) for row in data])
        return rope(data,64,10000,inverse=inverse)
    qref=rotate_ref(qb.reshape(t,64,512))
    kref=rotate_ref(kn.reshape(t,1,512)).reshape(t,512)
    sinks=parameter('attn_attn_sink')
    sink_attr='attention_sinks=array<f32:'+','.join(f'{v:.9e}' for v in sinks)+'>'
    if decode:
        length=min(position+1,128)
        write_slot=position%128
        cache=np.zeros((length,t,512),'f4')
        cache[:len(prior)]=prior
        old=model.input('old_cache',cache.reshape(length*t,512))
        new=model.reshape('new_kv',kr,(t,512))
        updated=model.op('updated_cache','update_rows',[old,new],(length*t,512),
                         f'offset={write_slot*t}:i64',generic=True)
        time_major=model.reshape('time_major',updated,(length,t,512))
        batched=model.op('request_caches','transpose',[time_major],(t,length,512),
                         'permutation=array<i64:1,0,2>',generic=True)
        keys=model.reshape('swa_kv',batched,(t,length,1,512))
        query=model.reshape('swa_query',qr,(t,1,64,512))
        context=model.op('swa','dense_attention',[query,keys,keys],(t,1,64,512),
                         f'scale={512**-.5:.9e}:f32,causal=false,query_position=0:i64,'+sink_attr)
        cache[write_slot]=kref
        gold['updated_cache']=cache.reshape(length*t,512)
        cref=np.stack([swa_reference(qref[b:b+1],cache[:,b],sinks,causal=False)[0] for b in range(t)])
    else:
        q=model.reshape('swa_query',qr,(1,t,64,512))
        k=model.reshape('swa_kv',kr,(1,t,1,512))
        context=model.op('swa','dense_attention',[q,k,k],(1,t,64,512),
                         f'scale={512**-.5:.9e}:f32,causal=true,query_position=0:i64,sliding_window=128:i64,'+sink_attr)
        cref=swa_reference(qref,kref,sinks,window=128,query_position=0).reshape(t,64,512)
    inv = model.rotary('context_inverse_rope',
                       model.reshape('context_heads', context, (t, 64, 512)), 64, True, **rotary_args)
    flat = model.reshape('context_flat', inv, (t, 32768))
    iref = rotate_ref(cref, inverse=True).reshape(t, 32768)
    gold['context'] = cref.reshape(t, 32768)
    gold['context_flat'] = iref
    return flat, iref, kref


def check_decode_outputs(actuals, gold, position, record):
    length = min(position + 1, 128)
    write_slot = position % 128
    t = len(actuals['kv_state'])
    cache = gold['updated_cache'].reshape(length, t, 512)
    ring = actuals['updated_cache'].reshape(length, t, 512)
    untouched = np.arange(length) != write_slot
    # read_bf16 returns float32 with the original BF16 word in its high bits.
    np.testing.assert_array_equal(ring[untouched].view('u4'), cache[untouched].view('u4'))
    np.testing.assert_array_equal(ring[write_slot].view('u4'), actuals['kv_state'].view('u4'))
    record['cache_bit_mismatches_against_prior_and_device_kv'] = 0
    request_metrics = [metric(row, expected) for row, expected in zip(actuals['moe_input'], gold['moe_input'])]
    record['request_moe_input'] = request_metrics
    for request, result in enumerate(request_metrics):
        assert result['finite'] and result['relative_l2'] < .01 and result['cosine'] > .9999, (request, result)
