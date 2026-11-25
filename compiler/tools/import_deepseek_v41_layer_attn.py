"""Import one layer's attention/mHC/FFN-norm weights under canonical role names.

Parameterised by layer so the same tool covers every representative layer of the
DeepSeek V4.1 backbone. FP32 mHC parameters keep their originals and get explicit
BF16 round-to-nearest-even copies; FP8 projections keep the checkpoint code and
the per-32x32 block scales. MoE expert tensors are deliberately out of scope.
"""
import argparse
import json
import math
from pathlib import Path
import struct
import numpy as np
from import_hf_decoder_layer import bf16_bits
import import_deepseek_v41_layer0_qkv as checkpoint
from import_deepseek_v41_layer0_qkv import (
    MODEL, REVISION, ROOT, INDEX_SHA, CONFIG_SHA, byte_range, sha, write_atomic)


def build_specs(text_config, blocks):
    hidden = text_config['hidden_size']
    rank = text_config['q_lora_rank']
    width = text_config['head_dim']
    heads = text_config['num_attention_heads']
    o_rank = text_config['o_lora_rank']
    o_groups = text_config['o_groups']
    specs = [
        ('attn_q_norm', 'attn.q_norm.weight', [rank], 'BF16', False),
        ('attn_kv_norm', 'attn.kv_norm.weight', [width], 'BF16', False),
        ('attn_norm', 'attn_norm.weight', [hidden], 'BF16', False),
        ('ffn_norm', 'ffn_norm.weight', [hidden], 'BF16', False),
        ('attn_attn_sink', 'attn.attn_sink', [heads], 'F32', False),
    ]
    for role, shape in (('wq_a', [rank, hidden]), ('wq_b', [heads * width, rank]),
                        ('wkv', [width, hidden]), ('wo_a', [o_groups * o_rank, o_groups * width]),
                        ('wo_b', [hidden, o_groups * o_rank])):
        scales = [(n + b - 1) // b for n, b in zip(shape, blocks)]
        specs.append(('attn_' + role + '_scale', 'attn.' + role + '.scale', scales,
                      'F8_E8M0', False))
        specs.append(('attn_' + role, 'attn.' + role + '.weight', shape, 'F8_E4M3', False))
    for branch in ('attn', 'ffn'):
        for role, shape in (('fn', [24, 20480]), ('scale', [3]), ('base', [24])):
            specs.append(('hc_' + branch + '_' + role, 'hc_' + branch + '_' + role,
                          shape, 'F32', True))
    return specs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cached-index', type=Path, required=True)
    p.add_argument('--model-config', type=Path, required=True)
    p.add_argument('--layer', type=int, required=True)
    p.add_argument('--output-side', action='store_true',
                   help='Import output projections, both mHC branches and the layer norms')
    p.add_argument('--chunk-bytes', type=int, default=256*1024)
    p.add_argument('--endpoint', default='',
                   help='checkpoint host root, e.g. https://hf-mirror.com/')
    p.add_argument('--cached-header', type=Path, default=None,
                   help='reuse an already-fetched safetensors header for this shard')
    a = p.parse_args()
    if not 1 <= a.chunk_bytes <= 16*1024*1024:
        p.error('--chunk-bytes must be between 1 byte and 16 MiB')
    a.output.mkdir(parents=True, exist_ok=True)
    endpoint = ROOT
    if a.endpoint:
        endpoint = a.endpoint.rstrip('/') + '/' + MODEL + '/resolve/' + REVISION + '/'
        checkpoint.ROOT = endpoint
    raw = a.cached_index.read_bytes()
    if sha(raw) != INDEX_SHA:
        raise ValueError('checkpoint index checksum mismatch')
    if sha(a.model_config.read_bytes()) != CONFIG_SHA:
        raise ValueError('model config checksum mismatch')
    config = json.loads(a.model_config.read_text())
    text_config = config['text_config']
    blocks = config['quantization_config']['weight_block_size']
    mapping = json.loads(raw)['weight_map']
    manifest = dict(model=MODEL, revision=REVISION, layer=a.layer, endpoint=endpoint,
                    index_sha256=INDEX_SHA, config_sha256=CONFIG_SHA,
                    weight_block_size=blocks,
                    scope='attention, mHC and FFN norm only; MoE experts excluded',
                    tensors={})
    manifest_path=a.output/'provenance.json'
    if manifest_path.is_file():
        previous=json.loads(manifest_path.read_text())
        if (previous['revision'],previous['layer'],previous['config_sha256'])!=(REVISION,a.layer,CONFIG_SHA):
            raise ValueError('Existing manifest belongs to another checkpoint or layer')
        manifest['tensors'].update(previous['tensors'])
    if a.output_side:
        manifest['scope']='output projections, both mHC branches, attention norm and FFN norm'
    headers = {}
    for role, suffix, shape, source_dtype, narrow in build_specs(text_config, blocks):
        if a.output_side and not (role.startswith(('hc_','attn_wo_')) or role in ('attn_norm','ffn_norm')):
            continue
        name = f'layers.{a.layer}.' + suffix
        if role in manifest['tensors']:
            prior=manifest['tensors'][role]
            if prior['name']!=name or prior['shape']!=shape:
                raise ValueError('Existing tensor metadata mismatch for '+name)
            files=[('file','sha256')]+([('original_file','original_sha256')] if narrow else [])
            if all((a.output/prior[f]).is_file() for f,_ in files):
                if any(sha((a.output/prior[f]).read_bytes())!=prior[h] for f,h in files):
                    raise ValueError('Existing tensor checksum mismatch for '+name)
                continue
        shard = mapping[name]
        if shard not in headers:
            if a.cached_header is not None:
                cached = json.loads(a.cached_header.read_text())
                base = cached.pop('_data_start')
                if cached.get('_shard', shard) != shard:
                    raise ValueError('cached header belongs to ' + str(cached.get('_shard')))
                headers[shard] = (base, cached)
            else:
                size = struct.unpack('<Q', byte_range(shard, 0, 7))[0]
                if size > 16 * 1024 * 1024:
                    raise ValueError('unexpected safetensors header size')
                headers[shard] = (size + 8, json.loads(byte_range(shard, 8, size + 7)))
        offset, header = headers[shard]
        entry = header[name]
        if entry['dtype'] != source_dtype or entry['shape'] != shape:
            raise ValueError(f'unexpected {name}: {entry}')
        start, end = entry['data_offsets']
        width = 2 if source_dtype == 'BF16' else 4 if source_dtype == 'F32' else 1
        if end - start != width * math.prod(shape):
            raise ValueError(f'byte count mismatch for {name}')
        data = b''.join(
            byte_range(shard, first, min(offset + end, first + a.chunk_bytes) - 1)
            for first in range(offset + start, offset + end, a.chunk_bytes))
        if narrow:
            values = np.frombuffer(data, dtype='<f4')
            if not np.isfinite(values).all():
                raise ValueError('non-finite checkpoint parameter')
            original = a.output / (role + '.fp32.bin')
            converted = a.output / (role + '.bf16.bin')
            payload = bf16_bits(values).tobytes()
            write_atomic(original, data)
            write_atomic(converted, payload)
            record = dict(name=name, shape=shape, source_dtype=source_dtype, dtype='BF16',
                          original_file=original.name, original_sha256=sha(data),
                          file=converted.name, sha256=sha(payload), bytes=len(payload))
        else:
            dest = a.output / (role + '.bin')
            write_atomic(dest, data)
            record = dict(name=name, shape=shape, source_dtype=source_dtype,
                          dtype=source_dtype, file=dest.name, sha256=sha(data),
                          bytes=len(data))
        record.update(url=endpoint + shard,
                      range_inclusive=[offset + start, offset + end - 1])
        manifest['tensors'][role] = record
        write_atomic(a.output / 'provenance.json',
                     (json.dumps(manifest, indent=2) + '\n').encode())
        print(f'{role:20} {record["dtype"]:9} {shape} {record["bytes"]}', flush=True)
    print(f'{len(manifest["tensors"])} roles -> {a.output / "provenance.json"}')


if __name__ == '__main__':
    main()
