"""Layer0 model-initial one-hot -> attention/mHC -> FFN mHC -> MoE input.

Only logical tensors and independent references are constructed in Python.
Layer 0 is the first layer of the backbone: the four residual streams start
one-hot, there is no Engram, and the FFN is MoE-only so router/experts and the
post-MoE update stay out of scope.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import model_evidence as proof
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ftlpu_frontend import export_model
from deepseek_v41_pre_moe_module import PreMoE
from deepseek_v41_swa_core_test import reference as swa_reference
from deepseek_v41_qkv_reference import rope
from deepseek_v41_mhc_test import reference as mixes_reference, collapse, expand, metric
from deepseek_v41_layer_swa import check_decode_outputs, load_cache
from deepseek_v41_qkv_norm_test import run, trace_times
from deepseek_v41_qkv_reference import REVISION, project_bf16_activation, project_grouped_bf16_activation
from import_hf_decoder_layer import bf16, read_bf16

LAYER = 0


def check_structure(out, graph):
    expected = {'q_a': (5120, 1280), 'kv_raw': (5120, 512),
                'q_b': (1280, 32768), 'o_a': (4096, 8192), 'o_b': (8192, 5120)}
    # Check each logical projection independently. Two different weights
    # can have the same K. A concatenated column count cannot identify them.
    families = {}
    for node in graph['nodes']:
        for page in node.get('native_projections', []):
            if page.get('weight_dtype') != 'f8E4M3FN':
                continue
            region, _, suffix = node['name'].partition('.')
            group = re.match(r'group(\d+)\.', suffix)
            index = int(group[1]) if group else 0
            families.setdefault(region, {}).setdefault(index, []).append(page)
    proof.require(len(families) == len(expected), 'unexpected FP8 projection count')
    roles = {}
    for name, (k, n) in expected.items():
        count = 8 if name == 'o_a' else 1
        matches = [region for region, groups in families.items()
                   if set(groups) == set(range(count)) and all(
                       sum(row['n'] for row in rows) == n//count and all(row['k'] == k for row in rows)
                       for rows in groups.values())]
        proof.require(len(matches) == 1, f'invalid FP8 page domain for {name}')
        tasks = [row for rows in families.pop(matches[0]).values() for row in rows]
        valid = bool(tasks) and sum(p['n'] for p in tasks) == n and all(
            p['kind'] == 'linear' and p['m'] == 32 and p['k'] == k and p['n'] % 64 == 0
            and p['rhs_scale_block_count'] == p['n'] // 32 * (k // 32) for p in tasks)
        roles[name] = dict(passed=valid, page_count=len(tasks), full_k=k, output_columns=n)
    groups = graph.get('projection_vector_overlap') or []
    result = dict(passed=all(r['passed'] for r in roles.values())
                  and all(g['status'] == 'enabled' for g in groups)
                  and not any('.qdq' in n['name'] for n in graph['nodes'])
                  and graph['native_output_archive_copies'] == 0,
                  projections=roles, overlap_groups=len(groups), nodes=len(graph['nodes']),
                  native_output_archive_copies=graph['native_output_archive_copies'])
    (out / 'structure.json').write_text(json.dumps(result, indent=2) + '\n')
    proof.require(result['passed'], result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir', 'target-config', 'weights', 'model-config', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--reuse-program', action='store_true')
    p.add_argument('--decode-batch32-from', type=Path,
                   help='Continue a verified L0 prefill or B32 decode cache with one token per request')
    p.add_argument('--compiler', type=Path, help='Override the compiler executable')
    a = p.parse_args()
    decode = a.decode_batch32_from is not None
    prior = None
    position = 0
    if decode:
        seed_dir = a.decode_batch32_from.resolve()
        position, prior = load_cache(seed_dir, LAYER)
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    proof.require(not any(out.glob('actual.*')) and not (out / 'runtime.pipeline.csv').exists(),
                  'use a fresh directory, or reuse a compile-only directory')
    target = json.loads(a.target_config.read_text(encoding='utf-8-sig'))
    arch = target['sxm']['transpose_architecture']
    proof.require(arch == 'fifo', 'L0 regression requires FIFO')
    config = json.loads(a.model_config.read_text())['text_config']
    proof.require(config['compress_ratios'][LAYER] == 0 and LAYER not in config['engram_layer_ids'], 'expected uncompressed attention without Engram')
    t, d = 32, 5120
    eps = config['rms_norm_eps']
    proof.require(config['hidden_size'] == d, 'unexpected hidden size')
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    meta = json.loads((a.weights / 'provenance.json').read_text())
    proof.require(meta['revision'] == REVISION and meta['layer'] == LAYER, 'wrong checkpoint revision or layer')
    proof.require(meta['config_sha256'] == digest(a.model_config), 'wrong checkpoint config')

    def load(role):
        e = meta['tensors'][role]
        path = a.weights / e['file']
        proof.require(digest(path) == e['sha256'], 'weight checksum mismatch')
        if e['dtype'] == 'BF16':
            return read_bf16(path, e['shape'])
        return np.fromfile(path, '<f4' if e['dtype'] == 'F32' else 'u1').reshape(e['shape'])

    gold = {}
    values = {}

    def parameter(role):
        if role in values:
            return values[role]
        value = load(role)
        values[role] = value
        return value

    rng = np.random.default_rng(411180 + (position+1 if decode else 0))
    x = bf16(np.zeros((t, 4, d), dtype='f4'))
    x[:, 0, :] = bf16(rng.normal(0, .3, (t, d)).astype('f4'))
    incoming = bf16(np.tile(np.array([1., 0., 0., 0.], dtype='f4'), (t, 1)))

    def mixes(branch, reference):
        roles = ['hc_' + branch + '_' + r for r in ('fn', 'scale', 'base')]
        params = [parameter(r) for r in roles]
        names = [branch + '_' + r for r in ('pre', 'post', 'comb', 'mix_projection')]
        refs = mixes_reference(reference, *params)
        gold.update(zip(names, refs))
        return refs

    ar = mixes('attn', x)

    def normalize(name, reference, role):
        gamma = parameter(role)
        v = reference.astype('f8')
        g = bf16((v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + eps) * gamma).astype('f4'))
        gold[name] = g
        return g

    norm = normalize('attention_rmsnorm', collapse(x, incoming), 'attn_norm')

    def project(name, reference, role, groups=1):
        w, s = parameter(role), parameter(role + '_scale')
        g = (project_grouped_bf16_activation(reference, w, s, groups) if groups > 1
             else project_bf16_activation(reference, w, s))
        gold[name] = g
        return g

    qa = project('q_a', norm, 'attn_wq_a')
    kv = project('kv_raw', norm, 'attn_wkv')
    qn = normalize('q_norm', qa, 'attn_q_norm')
    kn = normalize('kv_norm', kv, 'attn_kv_norm')
    qb = project('q_b', qn, 'attn_wq_b')

    def rotate(data, inverse=False):
        if not decode:
            return rope(data, 64, 10000., inverse=inverse)
        return np.concatenate([rope(row[None], 64, 10000., inverse=inverse, position=position)
                               for row in data])

    qref = rotate(qb.reshape(t, 64, 512))
    kref = rotate(kn.reshape(t, 1, 512)).reshape(t, 512)
    sinks = parameter('attn_attn_sink')
    if decode:
        cache = np.zeros((min(position+1, 128), t, 512), 'f4')
        cache[:len(prior)] = prior
        cache_input = cache.reshape(-1, 512).copy()
        cache[position % 128] = kref
        gold['updated_cache'] = cache.reshape(-1, 512)
        cref = np.stack([swa_reference(qref[i:i+1], cache[:, i], sinks, causal=False)[0]
                         for i in range(t)])
    else:
        cref = swa_reference(qref, kref, sinks, window=128)
    iref = rotate(cref, inverse=True).reshape(t, 32768)
    gold['context_flat'] = iref
    oa = project('o_a', iref, 'attn_wo_a', 8)
    ob = project('o_b', oa, 'attn_wo_b')
    residual = expand(ob, x, ar[1], ar[2])
    gold['attention_residual'] = residual

    mixes('ffn', residual)
    normalize('moe_input', collapse(residual, ar[0]), 'ffn_norm')
    gold['kv_state'] = kref

    names = ['moe_input', 'attention_residual', 'ffn_pre', 'ffn_post', 'ffn_comb', 'kv_state',
             'attn_pre', 'attn_post', 'attn_comb']
    names += ['attention_rmsnorm', 'q_a', 'kv_raw', 'q_norm', 'kv_norm', 'q_b',
              'context_flat', 'o_a', 'o_b']
    if decode:
        names.append('updated_cache')
    for name in names:
        np.save(out / (name + '.expected.npy'), gold[name])
    frontend = out / 'frontend'
    kernel = frontend / 'model.kernel.mlir'
    listing = frontend / 'inputs.txt'
    if not a.reuse_program:
        def weight(role):
            tensor = torch.from_numpy(values[role])
            kind = meta['tensors'][role]['dtype']
            if kind == 'BF16':
                return tensor.bfloat16()
            if kind == 'F32':
                return tensor.float()
            return tensor.view({'F8_E4M3': torch.float8_e4m3fn, 'F8_E8M0': torch.float8_e8m0fnu}[kind])

        model = PreMoE({key: weight(key) for key in values}, eps, position=position)
        inputs = (x, incoming, cache_input) if decode else (x, incoming)
        export_model(model.eval(), frontend,
                     example_inputs=tuple(torch.from_numpy(v).bfloat16() for v in inputs),
                     backend_tool=a.build_dir.resolve() / 'compiler' / 'ftlpu_opt.exe',
                     state={'cache': len(names)-1} if decode else None, materialize_inputs=True)
    # Guard the caller-provided inputs as well as the compiled artifact.
    user_inputs = (x, incoming, cache_input) if decode else (x, incoming)
    files = listing.read_text(encoding='utf8').splitlines()
    abi = json.loads((frontend/'bindings.json').read_bytes())
    user_files = [Path(files[row['index']]) for row in abi['operands'] if row['kind'] == 'USER_INPUT']
    for file, value in zip(user_files, user_inputs, strict=True):
        proof.require(file.read_bytes() == torch.from_numpy(value).bfloat16().view(torch.uint8).numpy().tobytes(),
                      'captured input differs from reference boundary')

    record = dict(status='preparing',
                  scope='Layer0 initial one-hot, attention/mHC and FFN mHC/input norm; '
                        'excludes MoE/router/experts and the post-MoE update',
                  layer=LAYER, sequence=t, input_shape=list(x.shape),
                  fixture='model-initial one-hot: stream 0 carries X, other streams zero; '
                          'incoming pre is [1,0,0,0] for every token',
                  precision='BF16 activation/mHC parameters and mix boundaries; official FP8 '
                            'projection weights dequantized to BF16; FP32 accumulation',
                  persistent_state=dict(kv=[t, 512], position=t),
                  outputs={n: list(gold[n].shape) for n in names},
                  limits=dict(relative_l2=.01, cosine=.9999),
                  raw_macro=True, command=[sys.executable, *sys.argv])
    if decode:
        record.update(batch=t,q_len=1,sequence=1,prior_position=position,next_position=position+1,
                      persistent_state=dict(kv=[min(position+1,128),t,512],position=position+1),state_source=str(seed_dir),
                      fixture='32 distinct new BF16 token inputs; forked common verified prefix for the first decode step',
                      scope='Layer0 B32 single-token SWA and mHC through the normalized MoE input; full live KV readback')
    exe = lambda area,name: (a.compiler.resolve() if area=='compiler' and a.compiler else a.build_dir.resolve()/area/(name+'.exe'))
    record['execution_command'] = [str(exe('runtime', 'compiled_stage_file_runner')),
                                   str(out / 'program.ftlpu'), str(out / 'inputs.txt'),
                                   str(out / 'actual'), str(out / 'runtime.pipeline.csv')]
    env = {k: v for k, v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1', FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=arch,
               FTLPU_GRAPH_PROGRESS='1', FTLPU_SESSION_PROGRESS='1')
    try:
        record['status']='checking_program' if a.reuse_program else 'compiling'
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        sig = {str(q.resolve()): digest(q) for q in (
            kernel, a.target_config, exe('compiler', 'ftlpu-compile'),
            exe('runtime', 'compiled_stage_file_runner'),
            exe('runtime', 'ftlpu_icu_program_export'), a.weights / 'provenance.json')}
        sig.update({str(Path(q).resolve()): digest(q) for q in
                    [*files, listing, frontend/'bindings.json', frontend/'capture.pt2', a.model_config]})
        manifest = out / 'compile_manifest.json'
        if a.reuse_program:
            prepared = json.loads(manifest.read_text())
            proof.require(prepared['signatures'] == sig, 'stale compilation inputs')
            for name in ('program.ftlpu', 'graph_plan.json', 'decoder_layer.schedule.mlir'):
                proof.require(prepared['files'][name] == digest(out / name), f'stale artifact: {name}')
            proof.require(prepared['bindings'] == proof.device_bindings(out, digest), 'stale device bindings')
        else:
            run([exe('compiler', 'ftlpu-compile'), '--input', kernel, '--input-stage', 'kernel', '--logical-inputs', listing,
                 '--target-config', a.target_config.resolve(), '--icu-compression', 'raw-macro',
                 '--mxm-execution', 'ws', '--verify-icu-issues', '--require-resolved-handoffs',
                 '--output', out / 'program.ftlpu'],
                out / 'compile.log', env)
            manifest.write_text(json.dumps(
                dict(signatures=sig, bindings=proof.device_bindings(out, digest), files={name: digest(out / name)
                     for name in ('program.ftlpu', 'graph_plan.json', 'decoder_layer.schedule.mlir')}),
                indent=2))
        graph = json.loads((out / 'graph_plan.json').read_text())
        check_structure(out, graph)
        layouts = json.dumps(graph) + (out / 'decoder_layer.schedule.mlir').read_text()
        proof.require('distributed16' not in layouts and 'distributed_16' not in layouts, 'expected planar layout')
        record['status'] = 'compiled_only'
        if a.prepare_only:
            return
        record['status'] = 'running'
        (out / 'summary.json').write_text(json.dumps(record, indent=2))
        run(record['execution_command'], out / 'execution.log', env)
        proof.trace(out / 'runtime.pipeline.csv')
        proof.checked_file(out / 'actual.runtime.ftlpu')
        errors = {}
        actuals = {}
        for i, name in enumerate(names):
            shape = gold[name].shape
            actual = read_bf16(out / f'actual.{i}.bin', shape)
            errors[name] = metric(actual, gold[name])
            actuals[name] = actual
        if decode:
            check_decode_outputs(actuals, gold, position, record)
        record['metrics'] = errors
        proof.check_pre_moe(errors)
        local = {}
        for name, source, role, groups in [('q_a', 'attention_rmsnorm', 'attn_wq_a', 1),
                                          ('kv_raw', 'attention_rmsnorm', 'attn_wkv', 1),
                                          ('q_b', 'q_norm', 'attn_wq_b', 1),
                                          ('o_a', 'context_flat', 'attn_wo_a', 8),
                                          ('o_b', 'o_a', 'attn_wo_b', 1)]:
            reference = (project_grouped_bf16_activation(actuals[source], values[role],
                                                         values[role + '_scale'], groups)
                         if groups > 1 else
                         project_bf16_activation(actuals[source], values[role],
                                                 values[role + '_scale']))
            local[name] = metric(actuals[name], reference)
            proof.require(np.array_equal(actuals[name].view('u4'), reference.view('u4')), (name, local[name]))
        post_reference = expand(actuals['o_b'], x, actuals['attn_post'], actuals['attn_comb'])
        local['attention_post'] = metric(actuals['attention_residual'], post_reference)
        proof.require(local['attention_post']['relative_l2'] < .01, 'attention residual L2 mismatch')
        proof.require(local['attention_post']['cosine'] > .9999, 'attention residual cosine mismatch')
        record['local_metrics'] = local
        run([exe('runtime', 'ftlpu_icu_program_export'), out / 'actual.runtime.ftlpu',
             out / 'runtime_icu_programs', '--pre-execution-dir', out / 'actual.pre_execution',
             '--compute-imem-segments'], out / 'export.log', env)
        stats = dict(re.findall(r'(\w+)=(\d+)', (out / 'execution.log').read_text().splitlines()[-1]))
        proof.check_device(stats)
        proof.icu(out / 'runtime_icu_programs/index.csv', target=target['target']['name'])
        record.update(status='passed', runtime=stats, timing=trace_times(out / 'runtime.pipeline.csv'))
    except Exception as error:
        record.update(status='failed', error=str(error))
        raise
    finally:
        (out / 'summary.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
