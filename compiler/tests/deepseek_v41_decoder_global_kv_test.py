"""Ratio-one global KV owner: checkpoint BF16 projection, norm, YaRN and cache append."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from deepseek_v41_global_kv_test import official_global_fp4_qdq, same_bits
from deepseek_v41_indexer_test import execute, rotary
from deepseek_v41_mhc_test import metric
from deepseek_v41_swa_test import Model
from import_deepseek_v41_layer0_qkv import pinned_config, REVISION
from import_hf_decoder_layer import bf16, read_bf16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('build-dir', 'target-config', 'weights', 'output-dir'):
        parser.add_argument('--' + field, type=Path, required=True)
    parser.add_argument('--tokens', type=int, default=32)
    parser.add_argument('--capacity', type=int, default=64)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--normalized-prefix', type=Path,
                        help='Post-RMSNorm BF16-valued activations from position zero through this call')
    args = parser.parse_args()
    cfg = json.loads(pinned_config())['text_config']
    meta_path = args.weights / 'provenance.json'
    manifest = json.loads(meta_path.read_text())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    layer = manifest['layer']
    assert manifest['revision'] == REVISION and layer in cfg['kv_source_layer_ids']
    assert cfg['compress_ratios'][layer] == 1
    d, h = cfg['hidden_size'], cfg['head_dim']
    def weight(name, shape):
        info = manifest['tensors'][name]
        path = args.weights / info['file']
        assert info['name'] == f'layers.{layer}.attn.compressor.{name}.weight'
        assert sha(path) == info['sha256'] and info['dtype'] == 'BF16' and info['shape'] == list(shape)
        return read_bf16(path, shape)
    wkv, gamma = weight('wkv', (h, d)), weight('norm', (h,))
    pos = 0
    cache = bf16(np.random.default_rng(2001).normal(0, .2, (args.capacity,h)).astype('f4'))
    if args.previous:
        last = json.loads((args.previous / 'summary.json').read_text())
        assert last['status'] == 'passed' and last['capacity'] == args.capacity and args.tokens == 1
        assert last['signatures']['target'] == sha(args.target_config) and last['weight_manifest'] == sha(meta_path)
        cache = np.load(args.previous / 'actual.cache.npy', allow_pickle=False)
        pos = last['position'] + last['tokens']
    t = args.tokens
    assert 0 < t <= args.capacity-pos
    if args.normalized_prefix:
        inputs=np.load(args.normalized_prefix,allow_pickle=False)
        assert inputs.dtype==np.float32 and inputs.shape==(pos+t,d) and np.isfinite(inputs).all()
        assert same_bits(bf16(inputs),inputs),'Expected BF16-valued normalized activations'
        if pos:
            assert hashlib.sha256(inputs[:pos].tobytes()).hexdigest()==last['normalized_prefix_sha256']
    else:
        inputs = bf16(np.random.default_rng(2002).normal(0,.2,(pos+t,d)).astype('f4'))
        if pos and 'normalized_prefix_sha256' in last:
            assert hashlib.sha256(inputs[:pos].tobytes()).hexdigest()==last['normalized_prefix_sha256']
    x = inputs[pos:]
    proj = bf16(inputs @ wkv.T)
    normalized = bf16(proj / np.sqrt(np.mean(proj*proj, axis=1, keepdims=True)+np.float32(cfg['rms_norm_eps'])) * gamma)
    yarn = cfg['rope_scaling']
    options = dict(theta=cfg['compress_rope_theta'], original=yarn['original_max_position_embeddings'],
                   factor=yarn['factor'], beta_fast=yarn['beta_fast'], beta_slow=yarn['beta_slow'])
    history = rotary(normalized,np.arange(pos+t),rd=cfg['qk_rope_head_dim'],**options)
    expected = cache.copy()
    expected[pos:pos+t] = history[pos:]
    gold = dict(projected=proj[pos:], latent=normalized[pos:], global_kv=history[pos:], cache=expected)
    out = args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    m = Model(out,False)
    for name, data in [('x',x), ('wkv',wkv), ('gamma',gamma), ('prior_cache',cache)]:
        m.input(name,data)
    wt=m.op('weight_t','transpose',['wkv'],(d,h),'permutation=array<i64:1,0>',generic=True)
    m.op('projected','matmul',['x',wt],(t,h),f'm={t}:i64,n={h}:i64,k={d}:i64,unit="MXM",rhs_scale=1.0:f32,mxm_precision="bf16"',generic=True)
    m.op('latent','rms_norm',['projected','gamma'],(t,h),'axis=1:i64,epsilon=1.0e-20:f32')
    q=m.reshape('head','latent',(t,1,h))
    rd=cfg['qk_rope_head_dim']
    attrs=(f'heads=1:i64,head_dim={h}:i64,rotary_dim={rd}:i64,rotary_offset={h-rd}:i64,interleaved=true,'
           f'position_offset={pos}:i64,theta={options["theta"]:.9e}:f32,yarn_original_length={options["original"]}:i64,'
           f'yarn_factor={options["factor"]:.9e}:f32,yarn_beta_fast={options["beta_fast"]:.9e}:f32,yarn_beta_slow={options["beta_slow"]:.9e}:f32')
    rotated=m.op('rotated','rope',[q],(t,1,h),attrs)
    m.reshape('global_kv',rotated,(t,h))
    m.op('cache','update_rows',['prior_cache','global_kv'],(args.capacity,h),f'offset={pos}:i64',generic=True)
    record,actual=execute(args,m,list(gold),gold,{n:'bf16' for n in gold},
        'Ratio-one global KV with normalized activations, external C2C cache handoff',
        dict(layer=layer,tokens=t,position=pos,capacity=args.capacity,weight_manifest=sha(meta_path),
             normalized_prefix_source=str(args.normalized_prefix) if args.normalized_prefix else 'seeded normalized-input fixture',
             normalized_prefix_sha256=hashlib.sha256(inputs.tobytes()).hexdigest(),
             limits=dict(relative_l2=.01,cosine=.9999),precision='BF16 cache, FP32 accumulation'),export_columns=False)
    try:
        for n in gold:
            err=record['metrics'][n]
            assert err['finite'] and err['relative_l2']<.01 and err['cosine']>.9999,(n,err)
        assert same_bits(actual['cache'][:pos],cache[:pos]) and same_bits(actual['cache'][pos+t:],cache[pos+t:])
        assert same_bits(actual['cache'][pos:pos+t],actual['global_kv'])
        err=metric(actual['cache'][:pos+t],history)
        assert err['relative_l2']<.01 and err['cosine']>.9999
        device_cache=actual['cache'][:pos+t]
        record.update(status='passed',live_cache_vs_unsplit=err,untouched_rows_exact=True,
                      bf16_vs_official_fp4_cache=metric(device_cache,official_global_fp4_qdq(history)),
                      isolated_cache_fp4_qdq=metric(device_cache,official_global_fp4_qdq(device_cache)))
    except Exception as exc:
        record.update(status='failed',error=str(exc))
        raise
    finally:
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':
    main()
