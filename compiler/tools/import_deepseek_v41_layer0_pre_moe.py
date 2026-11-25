"""Import layer-0 FFN norm and FFN mHC coefficients for the pre-MoE fixture.

Layer 0 carries no Engram and is the model's first layer, so the FFN mHC
coefficients and the FFN RMSNorm gamma are the only weights this stage needs
beyond the already-imported attention block. FP32 mHC parameters keep their
originals and get explicit BF16 round-to-nearest-even copies.
"""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import numpy as np
from import_hf_decoder_layer import bf16_bits
import import_deepseek_v41_layer0_qkv as checkpoint
from import_deepseek_v41_layer0_qkv import (
    MODEL, REVISION, ROOT, INDEX_SHA, CONFIG_SHA, byte_range, sha, write_atomic)

LAYER = 0

# role -> (checkpoint suffix, shape, checkpoint dtype, convert to BF16)
SPECS = (
    ('ffn_norm', 'ffn_norm.weight', [5120], 'BF16', False),
    ('hc_ffn_fn', 'hc_ffn_fn', [24, 20480], 'F32', True),
    ('hc_ffn_scale', 'hc_ffn_scale', [3], 'F32', True),
    ('hc_ffn_base', 'hc_ffn_base', [24], 'F32', True),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cached-index', type=Path, required=True)
    p.add_argument('--endpoint', default=os.environ.get('FTLPU_HF_ENDPOINT', ''),
                   help='checkpoint host root, e.g. https://hf-mirror.com/; '
                        'empty keeps the canonical huggingface.co root')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    endpoint = ROOT
    if a.endpoint:
        endpoint = a.endpoint.rstrip('/') + '/' + MODEL + '/resolve/' + REVISION + '/'
        checkpoint.ROOT = endpoint
    raw = a.cached_index.read_bytes()
    if sha(raw) != INDEX_SHA:
        raise ValueError('checkpoint index checksum mismatch')
    mapping = json.loads(raw)['weight_map']
    manifest = dict(model=MODEL, revision=REVISION, layer=LAYER,
                    index_sha256=INDEX_SHA, config_sha256=CONFIG_SHA,
                    endpoint=endpoint,
                    scope='layer-0 FFN norm and FFN mHC only; attention weights '
                          'come from the existing layer-0 directories',
                    tensors={})
    headers = {}
    for role, suffix, shape, source_dtype, narrow in SPECS:
        name = f'layers.{LAYER}.' + suffix
        shard = mapping[name]
        if shard not in headers:
            length = struct.unpack('<Q', byte_range(shard, 0, 7))[0]
            if length > 16 * 1024 * 1024:
                raise ValueError('unexpected safetensors header size')
            headers[shard] = (length + 8, json.loads(byte_range(shard, 8, length + 7)))
        offset, header = headers[shard]
        entry = header[name]
        if entry['dtype'] != source_dtype or entry['shape'] != shape:
            raise ValueError(f'unexpected {name}: {entry}')
        start, end = entry['data_offsets']
        width = 2 if source_dtype == 'BF16' else 4
        if end - start != width * math.prod(shape):
            raise ValueError(f'byte count mismatch for {name}')
        data = b''.join(
            byte_range(shard, first, min(offset + end, first + 256 * 1024) - 1)
            for first in range(offset + start, offset + end, 256 * 1024))
        if narrow:
            values = np.frombuffer(data, dtype='<f4')
            if not np.isfinite(values).all():
                raise ValueError('non-finite checkpoint parameter')
            original = a.output / (role + '.fp32.bin')
            converted = a.output / (role + '.bf16.bin')
            payload = bf16_bits(values).tobytes()
            write_atomic(original, data)
            write_atomic(converted, payload)
            record = dict(name=name, shape=shape, source_dtype=source_dtype,
                          dtype='BF16', original_file=original.name,
                          original_sha256=sha(data), file=converted.name,
                          sha256=sha(payload), bytes=len(payload))
        else:
            payload = data
            dest = a.output / (role + '.bin')
            write_atomic(dest, payload)
            record = dict(name=name, shape=shape, source_dtype=source_dtype,
                          dtype='BF16', file=dest.name,
                          sha256=sha(payload), bytes=len(payload))
        record.update(url=endpoint + shard, range_inclusive=[offset + start, offset + end - 1])
        manifest['tensors'][role] = record
        write_atomic(a.output / 'provenance.json',
                     (json.dumps(manifest, indent=2) + '\n').encode())
        print(role, shape, record['dtype'], record['bytes'], flush=True)


if __name__ == '__main__':
    main()
