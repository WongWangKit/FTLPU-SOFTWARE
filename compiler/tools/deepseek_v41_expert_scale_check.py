"""Find an expert-independent E8M0 scale, then verify every signed checkpoint weight."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from deepseek_v41_qkv_reference import E4M3FN, REVISION, scales


FP4_VALUES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def unpack(folder, manifest, name, n, k):
    def read(field):
        record = manifest['tensors'][name + '.' + field]
        payload = (folder / record['file']).read_bytes()
        if hashlib.sha256(payload).hexdigest() != record['sha256']:
            raise ValueError(f'{name}.{field} checksum mismatch')
        return np.frombuffer(payload, dtype='u1'), record
    packed, weight = read('weight')
    scale, scale_record = read('scale')
    if (weight['dtype'], weight['shape']) != ('I8', [n, k//2]):
        raise ValueError(f'Unexpected packed E2M1 storage {weight}')
    if (scale_record['dtype'], scale_record['shape']) != ('F8_E8M0', [n, k//32]):
        raise ValueError(f'Unexpected scale format {scale_record}')
    if packed.size != n*k//2 or scale.size != n*k//32:
        raise ValueError(f'Unexpected physical sizes for {weight["name"]}')
    if np.any(scale == 255):
        raise ValueError('Nonfinite E8M0 scale')
    codes = np.empty((n,k), dtype='u1')
    packed = packed.reshape(n,k//2)
    codes[:,::2] = packed & 15
    codes[:,1::2] = packed >> 4
    signed = np.copysign(FP4_VALUES[codes & 7], np.where(codes & 8, -1, 1).astype('f4'))
    scale = scale.reshape(n,k//32)
    values = signed.reshape(n,k//32,32) * scales(scale)[:,:,None]
    return values.reshape(n,k), scale


def lossless_fp8(values, row_scale, shared_scale=None):
    """Weight import only. Require bit-exact decoding, including signed zero."""
    n,k = values.shape
    # E2M1 tops out at 6, so even the largest row can be shifted up by six bits.
    exponent = row_scale.reshape(n//32,32,k//32).max(axis=1).astype('i2') - 6
    block_scale = (np.maximum(exponent, 0).astype('u1') if shared_scale is None else
                   np.full((n//32, k//32), shared_scale, dtype='u1'))
    factor = scales(block_scale)[:,None,:,None]
    blocks = values.reshape(n//32,32,k//32,32)
    magnitude = np.abs(blocks) / factor
    codes = np.searchsorted(E4M3FN[:127], magnitude).astype('u1')
    codes |= np.signbit(blocks).astype('u1') << 7
    decoded = E4M3FN[codes] * factor
    if not np.array_equal(decoded.view('u4'), blocks.view('u4')):
        raise ValueError('FP8 transport would change a checkpoint weight')
    return codes.reshape(n,k), block_scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifests = [json.loads((path/'provenance.json').read_text()) for path in args.weights]
    if len({(m['layer'],m['expert']) for m in manifests}) != len(manifests):
        raise ValueError('Duplicate input expert')
    if len({m['layer'] for m in manifests}) != 1 or any(m['revision'] != REVISION or m.get('shared') for m in manifests):
        raise ValueError('Expected routed experts from a single pinned layer')
    report = dict(revision=REVISION, layer=manifests[0]['layer'], experts=[m['expert'] for m in manifests],
                  projections={}, status='checking')
    for role in ('w1','w3','w2'):
        lo, hi = 254, 0
        for path, m in zip(args.weights, manifests):
            codes = np.fromfile(path/m['tensors'][role+'.scale']['file'], dtype='u1')
            lo, hi = min(lo, int(codes.min())), max(hi, int(codes.max()))
        # E2M1 values are multiples of 1/2 up to 6. E4M3 can represent
        # every such value under exponent shifts [-8,+6], including subnormals.
        lower, upper = max(0, hi-6), min(254, lo+8)
        if lower > upper:
            raise ValueError(f'{role}: no common scale guaranteed by exponents {lo}..{hi}')
        common = (lower+upper)//2
        checked = 0
        for path,m in zip(args.weights, manifests):
            n, packed_k = m['tensors'][role+'.weight']['shape']
            values, scales = unpack(path, m, role, n, packed_k*2)
            lossless_fp8(values, scales, common)
            checked += values.size
        report['projections'][role] = dict(common_e8m0=common, source_e8m0_range=[lo,hi],
                                            bit_exact_values=checked)
    report['status'] = 'passed'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
