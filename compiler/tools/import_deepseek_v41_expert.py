"""Extract the three packed projections for one routed expert at the pinned revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen
from time import sleep

import import_deepseek_v41_layer0_qkv as ck


def read_range(shard, start, end):
    data = bytearray()
    while start + len(data) < end:
        offset = start + len(data)
        last = min(end, offset + 512*1024) - 1
        for attempt in range(4):
            try:
                request = Request(ck.ROOT + shard + f'?expert_range={offset}-{last}&attempt={attempt}',
                                  headers={'Range': f'bytes={offset}-{last}', 'Accept-Encoding': 'identity'})
                with urlopen(request, timeout=90) as response:
                    if response.status != 206 or response.headers.get('Content-Range','').split('/')[0] != f'bytes {offset}-{last}':
                        raise ValueError('Invalid checkpoint range')
                    part = response.read(last-offset+2)
                    if not 0 < len(part) <= last-offset+1:
                        raise ValueError('Invalid checkpoint range length')
                    data.extend(part)
                break
            except (OSError, ValueError) as error:
                if attempt == 3:
                    raise
                sleep(2**attempt)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layer',type=int,default=0)
    role = parser.add_mutually_exclusive_group(required=True)
    role.add_argument('--expert', type=int)
    role.add_argument('--shared', action='store_true')
    parser.add_argument('--cached-index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoint', default='https://huggingface.co')
    args = parser.parse_args()
    index = args.cached_index.read_bytes()
    if ck.sha(index) != ck.INDEX_SHA:
        raise ValueError('Checkpoint index digest mismatch')
    mapping = json.loads(index)['weight_map']
    ck.ROOT = f'{args.endpoint.rstrip("/")}/{ck.MODEL}/resolve/{ck.REVISION}/'
    branch = 'shared_experts' if args.shared else f'experts.{args.expert}'
    prefix = f'layers.{args.layer}.ffn.{branch}.'
    keys = [f'{proj}.{field}' for proj in ('w1', 'w3', 'w2') for field in ('weight', 'scale')]
    headers = {}
    args.output.mkdir(parents=True, exist_ok=True)
    for shard in {mapping[prefix + key] for key in keys}:
        size, = struct.unpack('<Q', read_range(shard, 0, 8))
        if not 0 < size < 16 * 1024 * 1024:
            raise ValueError('Invalid safetensors header length')
        headers[shard] = size+8, json.loads(read_range(shard, 8, size+8))
    def extract(key):
        name = prefix + key
        shard = mapping[name]
        base, table = headers[shard]
        entry = table[name]
        start, end = [base + offset for offset in entry['data_offsets']]
        data = read_range(shard,start,end)
        ck.write_atomic(args.output / (key+'.bin'), data)
        print(name, entry['dtype'], entry['shape'], flush=True)
        return dict(name=name, file=key+'.bin', dtype=entry['dtype'], shape=entry['shape'],
                    sha256=ck.sha(data), shard=shard, byte_range=[start,end])
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = dict(zip(keys, pool.map(extract, keys)))
    ck.write_atomic(args.output/'provenance.json', json.dumps(dict(model=ck.MODEL,
                    revision=ck.REVISION, layer=args.layer, expert=args.expert, shared=args.shared, tensors=records), indent=2).encode())


if __name__ == '__main__':
    main()
