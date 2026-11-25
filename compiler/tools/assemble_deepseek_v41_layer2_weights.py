"""Assemble one layer-2 weight directory for the combined pre-MoE chain.

Layer 2 was imported piecewise while its attention sublayer, Compressor and
Indexer were being built, so the roles live in three directories under
different local names. This step copies the bytes under the canonical
pre-MoE role names, records the source directory and source role for every
tensor, and re-checks each SHA256. It never downloads anything and never
rewrites the source directories.

The Indexer shares the attention query projection and its norm. Those tensors
are imported twice by two different importers, so this step also asserts the
two copies are bit-identical instead of silently preferring one.
"""
import argparse
import hashlib
import json
from pathlib import Path

LAYER = 2

# directory -> {source role: canonical role}
SOURCES = (
    ('results/deepseek_v41_flash_layer2_attn_prefill/weights',
     {role: role for role in (
         'attn_norm', 'attn_q_norm', 'attn_kv_norm', 'attn_attn_sink',
         'attn_wq_a', 'attn_wq_a_scale', 'attn_wq_b', 'attn_wq_b_scale',
         'attn_wkv', 'attn_wkv_scale',
         'attn_wo_a', 'attn_wo_a_scale', 'attn_wo_b', 'attn_wo_b_scale',
         'ffn_norm',
         'hc_attn_fn', 'hc_attn_scale', 'hc_attn_base',
         'hc_ffn_fn', 'hc_ffn_scale', 'hc_ffn_base')}),
    ('results/deepseek_v41_flash_layer2_compressor_prefill/weights',
     {'wkv': 'comp_wkv', 'wgate': 'comp_wgate', 'norm': 'comp_norm'}),
    ('results/deepseek_v41_flash_layer2_indexer_prefill/weights',
     {'wq_b': 'idx_wq_b', 'wq_b_scale': 'idx_wq_b_scale',
      'weights_proj': 'idx_weights_proj', 'wk': 'idx_wk',
      'k_norm': 'idx_k_norm'}),
)

# The Indexer importer also emits the shared query path. Keep the attention
# copy, but require the duplicate to be byte-identical.
SHARED = (('wq_a', 'attn_wq_a'), ('wq_a_scale', 'attn_wq_a_scale'),
          ('q_norm', 'attn_q_norm'))

REQUIRED = {
    'attn_norm', 'attn_q_norm', 'attn_kv_norm',
    'attn_wq_a', 'attn_wq_a_scale', 'attn_wq_b', 'attn_wq_b_scale',
    'attn_wkv', 'attn_wkv_scale', 'attn_attn_sink',
    'attn_wo_a', 'attn_wo_a_scale', 'attn_wo_b', 'attn_wo_b_scale',
    'hc_attn_fn', 'hc_attn_scale', 'hc_attn_base',
    'ffn_norm', 'hc_ffn_fn', 'hc_ffn_scale', 'hc_ffn_base',
    'comp_wkv', 'comp_wgate', 'comp_norm',
    'idx_wq_b', 'idx_wq_b_scale', 'idx_weights_proj', 'idx_wk', 'idx_k_norm',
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
        # Seed the combined directory from the attention import, which is the
        # base set of 21 roles; the remaining sources are added below.
        base = a.root / SOURCES[0][0]
        base_manifest = json.loads((base / 'provenance.json').read_text())
        if base_manifest.get('layer') != LAYER:
            raise SystemExit('unexpected layer in ' + str(base / 'provenance.json'))
        out.mkdir(parents=True, exist_ok=True)
        for entry in base_manifest['tensors'].values():
            (out / entry['file']).write_bytes((base / entry['file']).read_bytes())
        manifest_path.write_text(json.dumps(base_manifest, indent=2) + '\n')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('layer') != LAYER:
        raise SystemExit('unexpected layer in ' + str(manifest_path))
    tensors = manifest['tensors']
    for relative, mapping in SOURCES:
        source = a.root / relative
        source_manifest = json.loads((source / 'provenance.json').read_text())
        if source_manifest.get('layer') != LAYER:
            raise SystemExit('unexpected layer in ' + str(source / 'provenance.json'))
        for source_role, role in mapping.items():
            entry = source_manifest['tensors'][source_role]
            src = source / entry['file']
            payload = src.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != entry['sha256']:
                raise SystemExit(f'source hash mismatch for {relative}:{source_role}')
            dest = out / (role + '.bin')
            if role in tensors:
                # Idempotent re-run: the seeded copy must already be the same
                # bytes, otherwise two sources disagree and the run must stop.
                if (out / tensors[role]['file']).read_bytes() != payload:
                    raise SystemExit(f'{role} already present with different bytes')
                print(f'{role:18} == {relative.split("/")[-2]}:{source_role} (unchanged)', flush=True)
                continue
            dest.write_bytes(payload)
            tensors[role] = dict(name=entry['name'], shape=entry['shape'],
                                 dtype=entry['dtype'], file=dest.name,
                                 sha256=digest, bytes=len(payload),
                                 assembled_from=dict(directory=relative, role=source_role,
                                                     file=entry['file'],
                                                     sha256=entry['sha256']))
            print(f'{role:18} <- {relative.split("/")[-2]}:{source_role}', flush=True)
    indexer = json.loads((a.root / SOURCES[2][0] / 'provenance.json').read_text())
    for source_role, role in SHARED:
        entry = indexer['tensors'][source_role]
        shared = tensors[role]
        if entry['sha256'] != shared['sha256']:
            raise SystemExit(f'Indexer and attention disagree on the shared tensor {role}')
        manifest.setdefault('shared_query_duplicates', {})[role] = dict(
            source_directory=SOURCES[2][0], source_role=source_role,
            sha256=entry['sha256'], bit_identical=True)
        print(f'{role:18} == Indexer:{source_role} (bit identical)', flush=True)
    missing = sorted(REQUIRED - set(tensors))
    if missing:
        raise SystemExit('missing roles: ' + ', '.join(missing))
    manifest['scope'] = ('layer-2 attention/mHC/FFN-norm assembled with the Compressor and '
                         'Indexer imports; MoE experts, router and the post-MoE update excluded')
    manifest['roles'] = sorted(tensors)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{len(tensors)} roles -> {manifest_path}')


if __name__ == '__main__':
    main()
