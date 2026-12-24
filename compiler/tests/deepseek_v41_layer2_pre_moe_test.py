"""Test the sparse decoder output path from device context to MoE input.

Take the sparse core's [T,64,512] context and the layer's original four
residual streams. Inverse YaRN RoPE uses the core's absolute position.
Eight groups of eight heads feed grouped O_A, followed by O_B, attention
mHC post, FFN mHC and FFN input normalization. Each input group fits a
single planar binding for both the S32 prefill and T1 decode fixtures.
"""
from device_target import sxm_architecture
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import numpy as np

from deepseek_v41_swa_test import Model
from deepseek_v41_mhc_test import reference as mixes_reference, collapse, expand, metric
from deepseek_v41_qkv_norm_test import run, trace_times
from deepseek_v41_qkv_reference import (REVISION, project_bf16_activation,
                                        project_grouped_bf16_activation)
from deepseek_v41_indexer_test import rotary
from import_hf_decoder_layer import bf16, read_bf16

tokens = 32
HIDDEN = 5120
WIDTH = 512
HEADS = 64
GROUPS = 8
# One memory region is one bank of one slice: 8192 rows, and bf16 has two byte
# planes, so a single binding holds at most 16384 rows. The sparse core's context
# is 32 x 32768 = 32768 rows, twice that. The inverse rotation does not mix heads,
# so the head axis is the tile axis, and eight heads per tile match o_groups=8:
# every tile then feeds exactly one group of the grouped O_A projection.
HEADS_PER_TILE = HEADS // GROUPS
TILE_WIDTH = HEADS_PER_TILE * WIDTH


def inverse_rotary(x, positions, rd=64, theta=10000., original=0, factor=1.,
                   beta_fast=32., beta_slow=1.):
    """Same schedule as deepseek_v41_indexer_test.rotary with the sine negated."""
    f = 1 / np.power(np.float32(theta), np.arange(0, rd, 2, dtype='f4') / rd)
    if original:
        low = max(np.floor(rd * np.log(original / (beta_fast * 2 * np.pi))
                           / (2 * np.log(theta))), 0)
        high = min(np.ceil(rd * np.log(original / (beta_slow * 2 * np.pi))
                           / (2 * np.log(theta))), rd - 1)
        ramp = np.clip((np.arange(rd // 2, dtype='f4') - np.float32(low))
                       / np.float32(max(high - low, 1e-3)), 0, 1)
        f = f / np.float32(factor) * ramp + f * (1 - ramp)
    angles = np.asarray(positions, dtype='f4')[:, None] * f[None, :]
    shape = (len(x),) + (1,) * (x.ndim - 2) + (rd // 2,)
    # The compiler stores the sine and cosine as FP32 coefficients. Evaluate
    # the transcendental in double before rounding once: NumPy's fast FP32
    # ufunc can choose the neighbouring coefficient at a BF16 midpoint.
    c = np.cos(angles.astype('f8')).astype('f4').reshape(shape)
    s = -np.sin(angles.astype('f8')).astype('f4').reshape(shape)
    out = x.copy()
    lo, hi = x[..., -rd::2], x[..., -rd + 1::2]
    out[..., -rd::2] = bf16(lo * c - hi * s)
    out[..., -rd + 1::2] = bf16(hi * c + lo * s)
    return out


def check_structure(out, graph, tokens, reused_attention=False):
    expected = {'o_a': (4096, 8192), 'o_b': (8192, 5120)}
    tile_rows = ((tokens + 31) // 32) * 32
    roles = {}
    for name, (k, n) in expected.items():
        tasks = [p for node in graph['nodes'] if node['name'].startswith(name + '.')
                 for p in node.get('native_projections', [])]
        valid = bool(tasks) and sum(p['n'] for p in tasks) == n and all(
            p['kind'] == 'linear' and p['m'] == tile_rows and p['k'] == k and p['n'] % 64 == 0
            and p['rhs_scale_block_count'] == p['n'] // 32 * (k // 32) for p in tasks)
        roles[name] = dict(passed=valid, page_count=len(tasks), full_k=k, output_columns=n)
    overlap = graph.get('projection_vector_overlap') or []
    has_attention_mixes = any(n['name'].startswith('attn_hc_mixes.') for n in graph['nodes'])
    has_ffn_mixes = any(n['name'].startswith('ffn_hc_mixes.') for n in graph['nodes'])
    result = dict(passed=all(r['passed'] for r in roles.values())
                  and has_ffn_mixes and (has_attention_mixes != reused_attention)
                  and all(g['status'] == 'enabled' for g in overlap)
                  and not any('.qdq' in n['name'] for n in graph['nodes'])
                  and graph['native_output_archive_copies'] == 0,
                  projections=roles, overlap_groups=len(overlap), nodes=len(graph['nodes']),
                  recomputes_entry_mixes=has_attention_mixes,
                  native_output_archive_copies=graph['native_output_archive_copies'])
    (out / 'structure.json').write_text(json.dumps(result, indent=2) + '\n')
    assert result['passed'], result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir', 'target-config', 'weights', 'model-config', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--context-run', type=Path, required=True,
                   help='accepted sparse-core result directory holding actual.context.npy')
    p.add_argument('--residual', type=Path, required=True,
                   help='logical four-stream input residual for this layer')
    p.add_argument('--entry-run', type=Path,
                   help='consume the accepted attention mHC coefficients from the same residual')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--reuse-program', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    p.add_argument('--icu-exporter', type=Path, help='Exporter compatible with the recorded program ISA')
    a = p.parse_args()
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert not a.verify_only or a.reuse_program
    config = json.loads(a.model_config.read_text())['text_config']
    yarn = config['rope_scaling']
    eps = config['rms_norm_eps']
    meta = json.loads((a.weights / 'provenance.json').read_text())
    layer = meta['layer']
    assert config['compress_ratios'][layer] in (1, 2)
    assert config['hidden_size'] == HIDDEN and config['head_dim'] == WIDTH
    assert config['num_attention_heads'] == HEADS and config['o_groups'] == GROUPS
    assert config['o_lora_rank'] == 1024 and config['qk_rope_head_dim'] == 64
    rope_options = dict(theta=config['compress_rope_theta'],
                        original=yarn['original_max_position_embeddings'],
                        factor=yarn['factor'], beta_fast=yarn['beta_fast'],
                        beta_slow=yarn['beta_slow'])

    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert meta['revision'] == REVISION
    assert meta['config_sha256'] == digest(a.model_config)
    context_path = a.context_run / 'actual.context.npy'
    upstream = json.loads((a.context_run / 'summary.json').read_text())
    assert upstream['status'] == 'passed'
    assert upstream.get('layer', 2) == layer
    context = np.load(context_path)
    tokens = upstream['tokens']
    position = upstream['position']
    assert tokens in (1, 32) and position >= 0
    batch = upstream.get('batch',1)
    positions = position + (np.zeros(tokens,dtype=int) if batch>1 else np.arange(tokens))
    assert context.shape == (tokens, HEADS, WIDTH), context.shape

    model = Model(out, quantize_activation=False)
    gold, values = {}, {}

    def parameter(role, bind=True):
        if role in values:
            return values[role]
        entry = meta['tensors'][role]
        path = a.weights / entry['file']
        assert digest(path) == entry['sha256']
        if entry['dtype'] == 'BF16':
            value = read_bf16(path, entry['shape'])
        else:
            value = np.fromfile(path, '<f4' if entry['dtype'] == 'F32' else 'u1') \
                .reshape(entry['shape'])
        if bind:
            model.input(role, value, {'BF16': 'bf16', 'F32': 'f32',
                                      'F8_E4M3': 'f8E4M3FN', 'F8_E8M0': 'f8E8M0FNU'}[entry['dtype']])
        values[role] = value
        return value

    def multiple(names, shapes, dtypes, opcode, operands, attrs):
        for n, s, dt in zip(names, shapes, dtypes):
            model.types[n] = model.ty(s, dt)
        model.ops.append(','.join('%' + n for n in names) + ' = "ftlpu.kernel.' + opcode +
                         '"(' + ','.join('%' + n for n in operands) + ') {' + attrs +
                         '} : (' + ','.join(model.types[n] for n in operands) + ') -> (' +
                         ','.join(model.types[n] for n in names) + ')')

    def mixes(branch, source, reference):
        roles = ['hc_' + branch + '_' + r for r in ('fn', 'scale', 'base')]
        params = [parameter(r) for r in roles]
        names = [branch + '_' + r for r in ('pre', 'post', 'comb', 'mix_projection')]
        multiple(names, [(tokens, 4), (tokens, 4), (tokens, 4, 4), (tokens, 24)],
                 ['bf16'] * 4, 'hc_mixes', [source] + roles,
                 'iterations=20:i64,epsilon=1.0e-6:f32,norm_epsilon=1.0e-20:f32,'
                 'ftlpu.logical_name="' + branch + '_hc_mixes"')
        refs = mixes_reference(reference, *params)
        gold.update(zip(names, refs))
        return refs

    def project(name, source, reference, role, grouped=1):
        w, s = parameter(role), parameter(role + '_scale')
        model.projection(name, source, role, role + '_scale', tokens, w.shape[0],
                         groups=grouped)
        gold[name] = (project_grouped_bf16_activation(reference, w, s, grouped)
                      if grouped > 1 else project_bf16_activation(reference, w, s))
        return gold[name]

    x = bf16(np.load(a.residual).astype('f4'))
    assert x.shape == (tokens, 4, HIDDEN) and np.isfinite(x).all()
    # The sparse core's context arrives as one [32, 64, 512] device tensor. Declare
    # it as eight head-group tiles instead: the byte content is unchanged, only the
    # external layout says the producer delivers 32768 rows in eight 4096-row
    # pieces, which is the only form a single memory region can hold.
    heads = [np.ascontiguousarray(context[:, g * HEADS_PER_TILE:(g + 1) * HEADS_PER_TILE, :])
             for g in range(GROUPS)]
    assert np.array_equal(np.concatenate(heads, axis=1), context)
    for g, head in enumerate(heads):
        model.input(f'context{g}', head)
    model.input('residual_in', x)

    entry_coefficients = {}
    entry_sources = {}
    if a.entry_run:
        e = json.loads((a.entry_run / 'summary.json').read_text())
        assert e['status'] == 'passed' and e['raw_macro'] and e['branch'] == 'attn'
        assert (e['layer'], e['revision'], e['tokens'], e['hidden']) == (layer, REVISION, tokens, HIDDEN)
        assert np.array_equal(read_bf16(a.entry_run / 'x.bin', x.shape), x)
        params = []
        for role in ('fn', 'scale', 'base'):
            param = 'hc_attn_' + role
            assert digest(a.entry_run / (role + '.bin')) == meta['tensors'][param]['sha256']
            params.append(parameter(param, bind=False))
        ar = mixes_reference(x, *params)
        for role, reference in zip(('pre', 'post', 'comb'), ar):
            name = 'attn_' + role
            path = a.entry_run / f"actual.{e['outputs'].index(role)}.bin"
            width = int(np.prod(reference.shape[1:]))
            columns = read_bf16(path, (width, tokens))
            model.input(name + '_input_columns', columns)
            flat = name if reference.ndim == 2 else name + '_input_flat'
            model.op(flat, 'transpose', [name + '_input_columns'], (tokens, width),
                     'permutation=array<i64:1,0>', generic=True)
            if reference.ndim > 2:
                model.reshape(name, flat, reference.shape)
            entry_coefficients[name] = columns.T.reshape(reference.shape)
            entry_sources[name] = dict(path=str(path.resolve()), sha256=digest(path))
    else:
        ar = mixes('attn', 'residual_in', x)
    rope_attributes = (f'head_dim={WIDTH}:i64,rotary_dim=64:i64,'
                       'rotary_offset=448:i64,interleaved=true,inverse=true,'
                       f'theta={float(rope_options["theta"]):.9e}:f32,'
                       f'yarn_original_length={rope_options["original"]}:i64,'
                       f'yarn_factor={float(rope_options["factor"]):.9e}:f32,'
                       f'yarn_beta_fast={float(rope_options["beta_fast"]):.9e}:f32,'
                       f'yarn_beta_slow={float(rope_options["beta_slow"]):.9e}:f32')
    if position:
        rope_attributes += f',position_offset={position}:i64'
    if batch>1:
        assert tokens==batch and upstream['sequence']==1
        rope_attributes += ',position_stride=0:i64'
    tiles = [model.op(f'context{g}_inverse_rope', 'rope', [f'context{g}'],
                      (tokens, HEADS_PER_TILE, WIDTH),
                      f'heads={HEADS_PER_TILE}:i64,' + rope_attributes)
             for g in range(GROUPS)]
    # Flattening [32, 64, 512] interleaves the eight tiles along the column axis, so
    # the gather is explicit. It is a logical view: the planner remaps element refs
    # onto the eight rope results and never allocates a 32768-row binding for it.
    sources, indices = [], []
    for t in range(tokens):
        for g in range(GROUPS):
            sources.extend([g] * TILE_WIDTH)
            indices.extend(range(t * TILE_WIDTH, (t + 1) * TILE_WIDTH))
    model.op('context_flat', 'indexed_view', tiles, (tokens, HEADS * WIDTH),
             'sources=array<i64:' + ','.join(map(str, sources)) +
             '>,indices=array<i64:' + ','.join(map(str, indices)) + '>',
             generic=True)
    gold['context_flat'] = inverse_rotary(context, positions,
                                          **rope_options).reshape(tokens, HEADS * WIDTH)

    oa = project('o_a', 'context_flat', gold['context_flat'], 'attn_wo_a', GROUPS)
    ob = project('o_b', 'o_a', oa, 'attn_wo_b')
    model.op('attention_residual', 'hc_post', ['o_b', 'residual_in', 'attn_post', 'attn_comb'],
             (tokens, 4, HIDDEN), generic=True)
    residual = expand(ob, x, ar[1], ar[2])
    gold['attention_residual'] = residual

    mixes('ffn', 'attention_residual', residual)
    model.op('ffn_input', 'hc_pre', ['attention_residual', 'attn_pre'],
             (tokens, HIDDEN), generic=True)
    folded = collapse(residual, ar[0])
    gamma = parameter('ffn_norm')
    model.op('moe_input', 'rms_norm', ['ffn_input', 'ffn_norm'], (tokens, HIDDEN),
             f'axis=1:i64,epsilon={eps:.9e}:f32')
    v = folded.astype('f8')
    gold['moe_input'] = bf16((v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + eps)
                              * gamma).astype('f4'))

    # context_flat is 32768 wide; exporting it plus a 32-row column copy does not fit
    # beside o_a. Its value is proven instead by the bit-exact o_a check below, which
    # feeds the reference inverse rotation into the same grouped projection.
    names = ['moe_input', 'attention_residual', 'o_a', 'o_b',
             'ffn_pre', 'ffn_post', 'ffn_comb']
    if not a.entry_run:
        names.extend(['attn_pre', 'attn_post', 'attn_comb'])
    column = {'moe_input', 'attention_residual', 'ffn_pre', 'ffn_post', 'ffn_comb',
              'attn_pre', 'attn_post', 'attn_comb'}
    if tokens == 1:
        column.clear()
    outputs = []
    for name in names:
        np.save(out / (name + '.expected.npy'), gold[name])
        value = name
        shape = [int(v) for v in model.types[name].split('<')[1].split('x')[:-1]]
        if len(shape) > 2:
            value = model.reshape(name + '_flat', name, (tokens, int(np.prod(shape[1:]))))
        if name not in column:
            outputs.append(value)
            continue
        width = int(np.prod(gold[name].shape[1:]))
        outputs.append(model.op(name + '_columns', 'transpose', [value], (width, tokens),
                                'permutation=array<i64:1,0>', generic=True))
    model.write(outputs, rope_tile_overlap=True)
    kernel = out / 'kernel.mlir'
    kernel.write_text(kernel.read_text().replace(
        'module attributes {', 'module attributes {ftlpu.native_output_pieces=true,', 1))

    record = dict(status='preparing',
                  scope=f'Layer{layer} output side: inverse YaRN RoPE, grouped O_A, O_B, attention '
                        'mHC post, FFN mHC mixes and FFN RMSNorm to the MoE input; excludes '
                        'MoE routing, experts and the post-MoE update',
                  layer=layer, sequence=1 if batch>1 else tokens, batch=batch, position=position, input_shape=list(x.shape),
                  fixture="sparse core's actual device context, delivered as eight head-group "
                          "tiles, plus the four-stream tensor recorded under residual_source; "
                          + ('accepted mHC coefficients from the entry program' if a.entry_run
                             else 'attention mixes recomputed from residual_in'),
                  entry_coefficients=entry_sources,
                  precision='BF16 activation/mHC parameters and mix boundaries; official FP8 '
                            'projection weights dequantized to BF16; FP32 accumulation',
                  rope=rope_options, outputs={n: list(gold[n].shape) for n in names},
                  limits=dict(relative_l2=.01, cosine=.9999), raw_macro=True,
                  context_source=str(context_path.resolve()),
                  context_sha256=digest(context_path),
                  context_tile_heads=HEADS_PER_TILE,
                  residual_source=str(a.residual.resolve()),
                  residual_sha256=digest(a.residual),
                  command=[sys.executable, *sys.argv])
    exe = lambda area, name: a.build_dir.resolve() / area / (name + '.exe')
    exporter = a.icu_exporter.resolve() if a.icu_exporter else exe('runtime','ftlpu_icu_program_export')
    record['exporter'] = dict(path=str(exporter), sha256=digest(exporter))
    record['execution_command'] = [str(exe('runtime', 'compiled_stage_file_runner')),
                                   str(out / 'program.ftlpu'), str(out / 'inputs.txt'),
                                   str(out / 'actual'), str(out / 'runtime.pipeline.csv')]
    record['verification_only'] = a.verify_only
    env = {k: v for k, v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1', FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture(a.target_config),
               FTLPU_GRAPH_PROGRESS='1', FTLPU_SESSION_PROGRESS='1')
    try:
        sig = {str(q.resolve()): digest(q) for q in (
            kernel, a.target_config, exe('compiler', 'ftlpu-compile'),
            exe('runtime', 'compiled_stage_file_runner'),
            exe('runtime', 'ftlpu_icu_program_export'), a.weights / 'provenance.json',
            context_path, a.residual)}
        sig.update({str(Path(q).resolve()): digest(q) for q in model.files})
        manifest = out / 'compile_manifest.json'
        if a.reuse_program:
            prepared = json.loads(manifest.read_text())
            if a.verify_only:
                # Offline verification consumes saved binaries and output buffers.
                # Preserve the original producer identities even after a shared build updates.
                semantic = lambda hashes: {k:v for k,v in hashes.items() if not k.lower().endswith('.exe')}
                assert semantic(prepared['signatures']) == semantic(sig)
                record['execution_tool_hashes'] = {k:v for k,v in prepared['signatures'].items()
                                                  if k.lower().endswith('.exe')}
                assert (out/'actual.runtime.ftlpu').is_file() and (out/'runtime.pipeline.csv').is_file()
                assert 'runtime program completed' in (out/'execution.log').read_text()
            else:
                assert prepared['signatures'] == sig
            assert prepared['program'] == digest(out / 'program.ftlpu')
        else:
            run([exe('compiler', 'ftlpu-compile'), '--input', kernel, '--input-stage', 'kernel',
                 '--target-config', a.target_config.resolve(), '--icu-compression', 'raw-macro',
                 '--mxm-execution', 'ws', '--output', out / 'program.ftlpu'],
                out / 'compile.log', env)
            manifest.write_text(json.dumps(
                dict(signatures=sig, program=digest(out / 'program.ftlpu')), indent=2))
        graph = json.loads((out / 'graph_plan.json').read_text())
        check_structure(out, graph, tokens, reused_attention=bool(a.entry_run))
        layouts = json.dumps(graph) + (out / 'decoder_layer.schedule.mlir').read_text()
        assert 'distributed16' not in layouts and 'distributed_16' not in layouts
        record['status'] = 'compiled_only'
        if a.prepare_only:
            return
        record['status'] = 'running'
        (out / 'summary.json').write_text(json.dumps(record, indent=2))
        if not a.verify_only:
            run([exe('runtime', 'compiled_stage_file_runner'), out / 'program.ftlpu',
                 out / 'inputs.txt', out / 'actual', out / 'runtime.pipeline.csv'],
                out / 'execution.log', env)
        errors, actuals = {}, dict(entry_coefficients)
        for i, name in enumerate(names):
            shape = gold[name].shape
            width = int(np.prod(shape[1:]))
            if name not in column:
                actual = read_bf16(out / f'actual.{i}.bin', shape)
            else:
                actual = read_bf16(out / f'actual.{i}.bin', (width, tokens)).T.reshape(shape)
            errors[name] = metric(actual, gold[name])
            actuals[name] = actual
        record['metrics'] = errors
        assert all(m['finite'] and m['relative_l2'] < .01 and m['cosine'] > .9999
                   for m in errors.values()), errors
        local = {}
        # o_a against the reference inverse rotation plus the same grouped projection is
        # bit-exact only if the inverse YaRN schedule and the projection both match.
        o_a_reference = project_grouped_bf16_activation(gold['context_flat'],
                                                       values['attn_wo_a'],
                                                       values['attn_wo_a_scale'], GROUPS)
        local['o_a'] = metric(actuals['o_a'], o_a_reference)
        assert np.array_equal(actuals['o_a'].view('u4'), o_a_reference.view('u4')), \
            local['o_a']
        o_b_reference = project_bf16_activation(actuals['o_a'], values['attn_wo_b'],
                                                values['attn_wo_b_scale'])
        local['o_b'] = metric(actuals['o_b'], o_b_reference)
        assert np.array_equal(actuals['o_b'].view('u4'), o_b_reference.view('u4')), \
            local['o_b']
        # The inverse rotation must invert the forward schedule, not just any rotation.
        round_trip = rotary(inverse_rotary(context, positions, **rope_options),
                            positions, **rope_options)
        local['context_round_trip'] = metric(round_trip, context)
        assert local['context_round_trip']['relative_l2'] < 1e-3, local['context_round_trip']
        post_reference = expand(actuals['o_b'], x, actuals['attn_post'], actuals['attn_comb'])
        local['attention_post'] = metric(actuals['attention_residual'], post_reference)
        assert local['attention_post']['relative_l2'] < .01
        assert local['attention_post']['cosine'] > .9999
        record['local_metrics'] = local
        run([exporter, out / 'actual.runtime.ftlpu',
             out / 'runtime_icu_programs', '--pre-execution-dir', out / 'actual.pre_execution',
             '--compute-imem-segments'], out / 'export.log', env)
        stats = dict(re.findall(r'(\w+)=(\d+)',
                                (out / 'execution.log').read_text().splitlines()[-1]))
        assert stats['host_operations'] == '0'
        record.update(status='passed', runtime=stats,
                      timing=trace_times(out / 'runtime.pipeline.csv'))
    except Exception as error:
        record.update(status='failed', error=str(error))
        raise
    finally:
        (out / 'summary.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
