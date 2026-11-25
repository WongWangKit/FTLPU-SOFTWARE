"""Assemble one layer-0 weight directory from the already-verified layer-0 imports.

Layer 0 was imported piecewise while the attention sublayer was being built, so
the roles live in four directories under different local names. This step copies
the bytes under the canonical pre-MoE role names, records the source directory
and source role for every tensor, and re-checks each SHA256. It never downloads
anything and never rewrites the source directories.
"""
import argparse
import hashlib
import json
from pathlib import Path

LAYER = 0

SOURCES = (
    ('results/deepseek_v41_flash_layer0_attention_rmsnorm/weights',
     {'attn_norm': 'attn_norm'}),
    ('results/deepseek_v41_flash_layer0_qkv_prefill/weights',
     {'q_norm': 'attn_q_norm', 'kv_norm': 'attn_kv_norm',
      'wq_a': 'attn_wq_a', 'wq_a_scale': 'attn_wq_a_scale',
      'wq_b': 'attn_wq_b', 'wq_b_scale': 'attn_wq_b_scale',
      'wkv': 'attn_wkv', 'wkv_scale': 'attn_wkv_scale'}),
    ('results/deepseek_v41_flash_layer0_swa_prefill/weights',
     {'attn_sink': 'attn_attn_sink',
      'wo_a': 'attn_wo_a', 'wo_a_scale': 'attn_wo_a_scale',
      'wo_b': 'attn_wo_b', 'wo_b_scale': 'attn_wo_b_scale'}),
    ('results/deepseek_v41_flash_layer0_mhc/weights',
     {'fn': 'hc_attn_fn', 'scale': 'hc_attn_scale', 'base': 'hc_attn_base'}),
)

REQUIRED = {
    'attn_norm', 'attn_q_norm', 'attn_kv_norm',
    'attn_wq_a', 'attn_wq_a_scale', 'attn_wq_b', 'attn_wq_b_scale',
    'attn_wkv', 'attn_wkv_scale', 'attn_attn_sink',
    'attn_wo_a', 'attn_wo_a_scale', 'attn_wo_b', 'attn_wo_b_scale',
    'hc_attn_fn', 'hc_attn_scale', 'hc_attn_base',
    'ffn_norm', 'hc_ffn_fn', 'hc_ffn_scale', 'hc_ffn_base',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    out = a.output if a.output.is_absolute() else a.root / a.output
    manifest_path = out / 'provenance.json'
    if not manifest_path.exists():
        raise SystemExit('run import_deepseek_v41_layer0_pre_moe.py first: ' + str(manifest_path))
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('layer') != LAYER:
        raise SystemExit('unexpected layer in ' + str(manifest_path))
    tensors = manifest['tensors']
    for relative, mapping in SOURCES:
        source = a.root / relative
        source_manifest = json.loads((source / 'provenance.json').read_text())
        for source_role, role in mapping.items():
            if role in tensors:
                raise SystemExit(f'{role} already present; refusing to overwrite')
            entry = source_manifest['tensors'][source_role]
            src = source / entry['file']
            payload = src.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != entry['sha256']:
                raise SystemExit(f'source hash mismatch for {relative}:{source_role}')
            dest = out / (role + '.bin')
            dest.write_bytes(payload)
            tensors[role] = dict(name=entry['name'], shape=entry['shape'],
                                 dtype=entry['dtype'], file=dest.name,
                                 sha256=digest, bytes=len(payload),
                                 assembled_from=dict(directory=relative, role=source_role,
                                                     file=entry['file'],
                                                     sha256=entry['sha256']))
            print(f'{role:18} <- {relative.split("/")[-2]}:{source_role}', flush=True)
    missing = sorted(REQUIRED - set(tensors))
    if missing:
        raise SystemExit('missing roles: ' + ', '.join(missing))
    manifest['scope'] = ('layer-0 attention/mHC weights assembled from the verified '
                         'layer-0 directories plus the FFN norm and FFN mHC import')
    manifest['roles'] = sorted(tensors)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{len(tensors)} roles -> {manifest_path}')


if __name__ == '__main__':
    main()
