"""Import one text router from the revision pinned by the DeepSeek tests."""
import argparse
import json
import struct
from pathlib import Path

import import_deepseek_v41_layer0_qkv as ck


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--cached-index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoint', default='https://huggingface.co')
    args = parser.parse_args()
    raw = args.cached_index.read_bytes()
    if ck.sha(raw) != ck.INDEX_SHA:
        raise ValueError('checkpoint index mismatch')
    mapping = json.loads(raw)['weight_map']
    ck.ROOT = f'{args.endpoint.rstrip("/")}/{ck.MODEL}/resolve/{ck.REVISION}/'
    args.output.mkdir(parents=True, exist_ok=True)
    headers = {}
    records = {}
    for role, shape in [('weight', [384, 5120]), ('bias', [384])]:
        name = f'layers.{args.layer}.ffn.gate.{role}'
        shard = mapping[name]
        if shard not in headers:
            length, = struct.unpack('<Q', ck.byte_range(shard, 0, 7))
            if not 0 < length < 16 * 1024 * 1024:
                raise ValueError('invalid header size')
            headers[shard] = length + 8, json.loads(ck.byte_range(shard, 8, length + 7))
        base, header = headers[shard]
        entry = header[name]
        expected_dtype = 'BF16' if role == 'weight' else 'F32'
        if entry['shape'] != shape or entry['dtype'] != expected_dtype:
            raise ValueError(f'unexpected router tensor {entry}')
        start, end = [base + x for x in entry['data_offsets']]
        chunk = 256 * 1024
        data = b''.join(ck.byte_range(shard, i, min(i + chunk, end) - 1)
                        for i in range(start, end, chunk))
        file = role + '.bin'
        ck.write_atomic(args.output / file, data)
        records[role] = dict(name=name, shard=shard, dtype=entry['dtype'], shape=shape,
                             file=file, byte_range=[start, end], sha256=ck.sha(data))
    manifest = dict(model=ck.MODEL, revision=ck.REVISION, index_sha256=ck.INDEX_SHA, layer=args.layer, tensors=records)
    ck.write_atomic(args.output / 'provenance.json', json.dumps(manifest, indent=2).encode())


if __name__ == '__main__':
    main()
