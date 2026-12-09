"""Layer-0 post-RoPE SWA boundary regression, two independent one-token requests."""
import argparse
import hashlib
import json
from math import ceil
import os
from pathlib import Path
import re

import numpy as np

from deepseek_v41_swa_test import Model
from deepseek_v41_swa_core_test import reference
from deepseek_v41_attention_input_test import check_icu_export, metrics
from deepseek_v41_qkv_norm_test import run, trace_times
from deepseek_v41_qkv_reference import REVISION
from import_hf_decoder_layer import read_bf16


def numerator_access(plan):
    stages = {}
    pattern = re.compile(r'^(.+\.kv\d+)\.(numerator_scale|numerator_add)(?:[._].*)?$')
    for node in plan['nodes']:
        match = pattern.fullmatch(node['name'])
        if match and 'access_plans' in node:
            tile, operation = match.groups()
            stage = stages.setdefault(tile, {}).setdefault(operation, {'copies': 0, 'reads': {0: [], 1: []}})
            for access in node['access_plans']:
                stage['reads'][access['input']].append(access['decision'])
    for transfer in plan['linker_mem_transports']:
        match = pattern.fullmatch(transfer['phase'])
        if match:
            tile, operation = match.groups()
            stages[tile][operation]['copies'] += transfer['vectors'] * transfer['byte_planes']
    return stages


def check_direct_row_scale(plan_path, control_path, expected_tiles):
    plan = json.loads(plan_path.read_text())
    current = numerator_access(plan)
    if len(current) != expected_tiles:
        raise ValueError(f'Expected {expected_tiles} SWA recurrence tiles, found {len(current)}')
    control = numerator_access(json.loads(control_path.read_text())) if control_path else None
    if control is not None and current.keys() != control.keys():
        raise ValueError('The compared plans must contain matching SWA recurrence tiles')
    rows = {}
    for name, stages in current.items():
        row = {}
        for step, partitioned_read in [('scale', 'partitioned_row_scale_read'), ('add', 'partitioned_add_read')]:
            operation = 'numerator_' + step
            stage = stages[operation]
            for operand, decisions in stage['reads'].items():
                if not decisions or not set(decisions) <= {'address_view', partitioned_read}:
                    raise ValueError(f'{name}.{operation} input {operand} requires a direct read, got {decisions}')
            if stage['copies']:
                raise ValueError(f'{name}.{operation} requires {stage["copies"]} extra transport vector planes')
            row[step+'_after'] = stage['copies']
            row[step+'_reads'] = stage['reads']
            if control is not None:
                row[step+'_before'] = control[name][operation]['copies']
        rows[name] = row
    context_export = [t for t in plan['linker_mem_transports']
                      if t['reason'] == 'graph_result_export' and t['phase'] == 'validation_export.0']
    export_stats = dict(output_index=0, transfers=len(context_export),
                        vector_byte_planes=sum(t['vectors'] * t['byte_planes'] for t in context_export))
    if context_export:
        raise ValueError(f'The SWA context output still requires on-chip export copies: {export_stats}')
    return dict(unit='transported vector byte planes', tiles=rows, context_export=export_stats)


def check_runtime_budget(timing):
    # Recorded LPU32 raw-macro run of this two-request, 128-row ring fixture.
    # Keep cold ingress inside the first window and diagnostic export outside.
    limits = {'cold_cycles_through_compute': 63711, 'invocation_cycles': 47503}
    measured = {key: timing[key] for key in limits}
    for key, limit in limits.items():
        if measured[key] > limit:
            raise ValueError(f'SWA batch2 performance regression: {key}={measured[key]}, budget={limit}')
    return {'limits': limits, 'measured': measured}


def main():
    root = Path(__file__).resolve().parents[2]
    results = root/'results'
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'For an A/B run use identical runtime executables in both toolchains. First run the old compiler '
        'with --build-dir OLD --output-dir CONTROL --allow-materialized-numerator. Run the new compiler '
        'with --build-dir NEW --output-dir CANDIDATE --require-direct-row-scale CONTROL/graph_plan.json.'))
    parser.add_argument('--build-dir', type=Path,
                        default=root/'build-ftlpu-vs2026-direct',
                        help='Toolchain with compiler/ and runtime/ executables (default: build-ftlpu-vs2026-direct)')
    parser.add_argument('--output-dir', type=Path,
                        default=results/'deepseek_v41_flash_layer0_swa_batch2_decode')
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--allow-materialized-numerator', action='store_true',
                        help='Allow the old baseline compiler to copy the numerator. Use a separate --output-dir.')
    checks.add_argument('--require-direct-row-scale', type=Path, metavar='CONTROL_GRAPH_PLAN',
                        help='Also report pre-change transfers from a same-fixture baseline run')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    build = args.build_dir.resolve()
    if args.require_direct_row_scale and args.require_direct_row_scale.resolve() == out/'graph_plan.json':
        parser.error('The control graph plan must be kept in a separate output directory')
    config = results/'deepseek_v41_flash_layer0_attention_mhc_prefill/target_config.json'
    inputs = results/'deepseek_v41_flash_layer0_attention_mhc_prefill_seq160'
    sink_dir = results/'deepseek_v41_flash_layer0_swa_prefill/weights'
    manifest=json.loads((sink_dir/'provenance.json').read_text())
    sink_file=sink_dir/'attn_sink.bin'
    assert manifest['revision']==REVISION and hashlib.sha256(sink_file.read_bytes()).hexdigest()==manifest['tensors']['attn_sink']['sha256']
    sinks=np.fromfile(sink_file,'<f4')
    heads=len(sinks)
    q_source=np.load(inputs/'q_rope_out.expected.npy').reshape(-1,heads,512)
    kv_source=np.load(inputs/'kv_rope_out.expected.npy')
    # A consistent sign flip preserves the single-request dot products but
    # makes request mix-ups visible in V and the resulting contexts.
    queries=np.stack([q_source[127],-q_source[128]])[:,None]
    histories=[kv_source[:127],-kv_source[:128]]
    current=np.stack([kv_source[127],-kv_source[128]])
    cache=np.empty((2,128,512),'f4')
    cache[0,:127]=histories[0]
    cache[0,127]=17.0
    cache[1]=histories[1]
    pos=np.array([[127.,128.]],dtype='f4')
    model=Model(out,False)
    model.input('q',queries)
    model.input('old',cache.reshape(256,512))
    model.input('position',pos,'f32')
    state='old'
    for batch in range(2):
        new=model.input('new'+str(batch),current[batch:batch+1])
        slot=int(pos[0,batch])%128
        state=model.op('cache'+str(batch),'update_rows',[state,new],(256,512),
                       f'offset={128*batch+slot}:i64',generic=True)
    kv=model.reshape('resident',state,(2,128,1,512))
    # Each visible ring now contains exactly the 128 causal keys. Physical
    # key order is immaterial for one post-RoPE query sharing the same K/V.
    y=model.op('swa','dense_attention',['q',kv,kv],(2,1,heads,512),
               f'scale={512**-.5:.12g}:f32,causal=false,query_position=0:i64,attention_sinks=array<f32:'+
               ','.join(f'{v:.9e}' for v in sinks)+'>')
    next_pos=model.op('next_position','vector_alu',['position','position'],(1,2),
                      'kind="add",reduce=false,use_immediate=true,immediate=1.0:f32','f32')
    model.write([model.reshape('context',y,(2,heads*512)),state,next_pos])
    report=dict(status='compiling',scope='post-RoPE layer-0 SWA alone',batch=2,heads=heads,
                q_len=1,prior_positions=[127,128],ring_capacity=128,static_write_slots=[127,0],
                limits=dict(relative_l2=.01,cosine=.9999),revision=REVISION,
                fixture='Cached reference Q and KV after RoPE; request 1 uses a sign flip of Q and KV',
                readback='Both complete 128x512 BF16 updated cache images, both positions and both contexts')
    summary=out/'summary.json'
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='wide')
    try:
        summary.write_text(json.dumps(report,indent=2))
        run([build/'compiler/ftlpu-compile.exe','--input',out/'kernel.mlir','--input-stage','kernel',
             '--target-config',config,'--icu-compression','raw-macro','--output',out/'program.ftlpu'],out/'compile.log',env)
        report['status']='executing'
        summary.write_text(json.dumps(report,indent=2))
        run([build/'runtime/compiled_stage_file_runner.exe',out/'program.ftlpu',out/'inputs.txt',
             out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        run([build/'runtime/ftlpu_icu_program_export.exe',out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
             '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        check_icu_export(out/'runtime_icu_programs')
        actual=read_bf16(out/'actual.0.bin',(2,heads,512))
        ring=read_bf16(out/'actual.1.bin',cache.shape)
        next_pos=np.fromfile(out/'actual.2.bin','<f4')
        np.testing.assert_array_equal(next_pos,pos.ravel()+1)
        report['next_positions']=next_pos.tolist()
        report['requests']=[]
        for b in range(2):
            sequence=np.vstack((histories[b],current[b]))
            chronological=sequence[-128:]
            expected=np.roll(chronological,len(sequence)%128,axis=0)
            np.testing.assert_array_equal(ring[b].view('u4'),expected.view('u4'))
            gold=reference(queries[b],chronological,sinks,causal=False)[0]
            score=metrics(actual[b],gold)
            report['requests'].append(score)
            assert score['finite'] and score['relative_l2']<.01 and score['cosine']>.9999,score
            if len(sequence)>128:
                stale=reference(queries[b],sequence,sinks,causal=False)[0]
                report['retain_evicted_token_relative_l2']=metrics(stale,gold)['relative_l2']
                assert report['retain_evicted_token_relative_l2']>.01
        report['runtime']={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',(out/'execution.log').read_text().splitlines()[-1])}
        assert report['runtime']['host_operations']==0
        report.update(status='passed',timing=trace_times(out/'runtime.pipeline.csv'))
        if not args.allow_materialized_numerator:
            report['performance_budget'] = check_runtime_budget(report['timing'])
            topology = json.loads(config.read_text())['topology']
            tile = topology['tiles_per_slice'] * topology['lanes_per_tile']
            batch, query_tokens, query_heads, _ = queries.shape
            query_tiles = ceil(batch / topology['hemispheres']) * ceil(query_tokens * query_heads / tile)
            expected_updates = query_tiles * (ceil(cache.shape[1] / tile) - 1)
            report['direct_row_scale'] = check_direct_row_scale(out/'graph_plan.json', args.require_direct_row_scale,
                                                              expected_updates)
        summary.write_text(json.dumps(report,indent=2))
        run(['node',root/'tools/pipeline_viewer/validate_runtime_csv.cjs',out],out/'pipeline_parser.log',env)
    except Exception as exc:
        report.update(status='failed',error=str(exc))
        raise
    finally:
        summary.write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
