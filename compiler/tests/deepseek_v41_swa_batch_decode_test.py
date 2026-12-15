"""Layer-0 post-RoPE SWA boundary regression, independent one-token requests."""
import argparse
import csv
from collections import Counter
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


def check_direct_row_scale(plan_path, control_path, expected_tiles, *, window=None):
    plan = json.loads(plan_path.read_text())
    current = numerator_access(plan)
    if not current and window is not None:
        # A full-window PV contracts all K tiles in the MXM accumulator.
        # Require the complete graph and native reduction runs in lieu of
        # checking edges of numerator nodes that no longer exist.
        query_tiles, keys, width, tile, commands = window
        names = [node['name'] for node in plan['nodes']]
        for suffix in ('.row_max', '.shift_exp', '.row_sum', '.probability_bf16', '.normalize'):
            assert sum(n.endswith(suffix) for n in names) == query_tiles, suffix
        assert not any('.numerator_' in n or '.rescale' in n for n in names)
        assert sum('.pv.col' in n and n.endswith('.k0') for n in names) == query_tiles * (width // tile)
        assert sum('.kqt.' in n and n.endswith('.k0') for n in names) == query_tiles * (keys // tile)
        assert not any(n.endswith('.kqt.cast') for n in names)
        # Each chain first compares two distinct BF16 stripes, then folds
        # the maximum. Sum must still visit every key in FP32 order.
        reductions = [c for c in commands if int(c['flags']) == 3]
        assert len(reductions) == 2 * query_tiles
        for count, first, feedback in ((keys // 2, 5, 29), (keys, 32, 25)):
            assert sum((int(c['active_mask']), int(c['repeat']), int(c['Q0']), int(c['Q1']))
                       == (3, count, first, feedback) for c in reductions) == query_tiles
        expected_tiles = 0
    if len(current) != expected_tiles:
        raise ValueError(f'Expected {expected_tiles} SWA recurrence tiles, found {len(current)}')
    control = numerator_access(json.loads(control_path.read_text())) if control_path else None
    if control is not None and current and current.keys() != control.keys():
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
    return dict(unit='transported vector byte planes', tiles=rows, context_export=export_stats,
                strategy='online' if current else 'resident_window',
                removed_updates=len(control) if control and not current else 0)


def runtime_budget(timing, utilization, batch=2):
    # Keep both historical baselines visible. Only the net window counts
    # towards the 50% requirement, including on-chip transport and bubbles.
    # For a larger batch the fallback baseline is serial B2 invocations.
    limits = {'cold_cycles_through_compute': 63711, 'invocation_cycles': 47503} if batch==2 else {
        'cold_cycles_through_compute': 47562*(batch//2), 'invocation_cycles': 26890*(batch//2)}
    # Also enforce the same-batch baseline, including ingress. A change of
    # task layout must not improve net time by hiding extra input traffic.
    baseline = {2: (39506,23332), 32: (428269,320706), 64: (866279,651375)}
    if batch in baseline:
        cold_before, net_before = baseline[batch]
        limits['cold_cycles_through_compute'] = min(limits['cold_cycles_through_compute'], cold_before)
        limits['invocation_cycles'] = min(limits['invocation_cycles'], net_before)
    measured = {key: timing[key] for key in limits}
    net = utilization['net']
    slots = utilization['mxm_busy_slot_cycles']
    max_net = 2 * slots // utilization['mxm_units']
    return dict(limits=limits, measured=measured, historical_regressions=[
        key for key, limit in limits.items() if measured[key] > limit],
        window='net', target_mxm=0.5, max_net_cycles=max_net,
        actual_net_cycles=net['cycles'], actual_mxm=net['mxm'],
        passed=net['cycles']<=max_net and all(measured[k]<=v for k,v in limits.items()))


def check_kv_reads(out, words):
    plan = json.loads((out/'graph_plan.json').read_text())
    copies = [t for t in plan['linker_mem_transports'] if t['phase'].endswith('.kv_rows')]
    reads = sum(t['vectors'] for t in copies)
    taps = sum(t['vectors'] for t in copies if t['local_tap'])
    # A direct view can remove a copy entirely. Otherwise each KV word
    # should supply both mirrored consumers with a single read.
    assert reads <= words, (reads, words)
    programmed = 0
    for path in (out/'runtime_icu_programs').glob('mem_*.icu.csv'):
        with path.open(newline='') as f:
            for row in csv.DictReader(line for line in f if not line.startswith('#')):
                if row['phase']=='execution' and row['opcode']=='MEM_WRITE_TAP_MACRO':
                    programmed += int(row['expanded_fu_issues'])
    with (out/'runtime.pipeline.csv').open(newline='') as f:
        issued = sum((int(row['end'])-int(row['start'])) *
                     (int(row['outer_count'])*int(row['inner_count'])-int(row['skip_first']))
                     for row in csv.DictReader(f) if row['resource'].endswith('.WriteTap'))
    assert issued == programmed and issued >= 2*taps, (issued, programmed, taps)
    return dict(kv_word_reads=reads, kv_word_taps=taps, total_tap_byte_plane_issues=issued)


def check_paired_transposes(out, graph, shape, tile, launches):
    """Check actual E/W launches in original graph time, excluding task launch overhead."""
    batch, keys, width = shape
    columns = [r for r in graph['physical_schedule']['regions'] if r.get('role') == 'fifo_column']
    assert len(columns) == (batch//2)*(width//tile)
    plan_lines = [line for line in (out/'symbolic.plan.mlir').read_text().splitlines()
                  if 'contract = "gather_paired_fifo_rows"' in line]
    assert len(plan_lines) == len(columns)*(keys//tile)
    assert all(f'east_first_rows = {tile} : i64' in line and
               'distinct_destination_queues = true' in line for line in plan_lines)
    expected = set()
    for r in columns:
        assert r['sram_closed'] and r['end']-r['start'] == keys
        expected.update(range(r['start'],r['end'],tile))
    assert len(expected) == len(columns)*(keys//tile)
    for side in ('E','W'):
        assert len(launches[side]) == len(set(launches[side]))
        assert expected.issubset(launches[side]), f'missing local V transpose on {side}'
    return dict(columns=len(columns), tiles_per_side=len(expected), interval=tile)


def check_shared_value_fifo(out, timing, shape, tile):
    """Compare the scheduled V tile launches with both executed SXM queues."""
    batch, keys, width = shape
    graph = json.loads((out/'graph_plan.json').read_text())
    joins = {n['node'] for n in graph['nodes']
             if '.pv.' in n['name'] and n.get('access_decision')=='independent_fifo_transpose_queues'}
    assert batch%2==0 and len(joins)==(batch//2)*(width//tile)
    per_column = keys//tile
    regions = [r for r in graph['physical_schedule']['regions'] if r['node'] in joins]
    assert len(regions)==len(joins) and all(r['sram_closed'] for r in regions)
    origin = timing['initial_ingress_cycles']
    with (out/'runtime.pipeline.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))

    def events(resource):
        for row in rows:
            if row['resource']!=resource:
                continue
            for j in range(int(row['outer_count'])):
                for i in range(int(row['inner_count'])):
                    if not j and i<int(row['skip_first']):
                        continue
                    shift = i*int(row['inner_interval']) + j*int(row['outer_interval'])
                    yield int(row['start'])+shift, int(row['end'])+shift

    sides = []
    local_launches = {}
    for side in ('E','W'):
        with (out/'runtime_icu_programs'/f'sxm_transpose_{side}.icu.csv').open(newline='') as f:
            programs = csv.DictReader(line for line in f if not line.startswith('#'))
            starts = sorted(origin+int(row['start_cycle']) for row in programs
                            if row['phase']=='execution' and row['opcode']=='SXM_TRANSPOSE_MACRO')
        local_launches[side] = [t-origin for t in starts]
        spans = sorted(events(f'SXM.{side}.Transpose'))
        assert starts==[a for a,_ in spans], 'SXM ICU and runtime launch times disagree'
        active = set()
        for r in regions:
            chunk = [(a,b) for a,b in spans if r['start']<=a-origin<r['end']]
            assert len(chunk)==per_column and all(y[0]-x[0]==tile for x,y in zip(chunk,chunk[1:]))
            for a,b in chunk:
                active.update(range(a,b))
        sides.append(active)
    check_paired_transposes(out, graph, shape, tile, local_launches)
    assert sides[0]==sides[1]
    busy = {t for a,b in events('VXM.CommandBusy') for t in range(a,b)}
    assert busy & sides[0], 'shared V preparation did not overlap VXM execution'
    columns=width//tile
    pv = sorted((a,b) for a,b in events('MXM.E0.Compute') if b-a==keys)[:columns]
    assert len(pv)==columns
    assert pv[-1][1]-pv[0][0] <= 2*columns*keys, 'first PV group below 50% local occupancy'
    return dict(columns=columns, request_pairs=batch//2, tiles_per_side=len(joins)*per_column, interval=tile,
                overlap_vxm_command_cycles=len(busy & sides[0]),
                first_pv_compute_span=pv[-1][1]-pv[0][0])


def check_matrix_overlap(out, timing, width, intervals, starts):
    """Measure actual KQ launches against KV taps and context conversion."""
    origin = timing['initial_ingress_cycles']
    def span(resource, duration=None):
        return {t for begin,end in starts(resource) if duration is None or end-begin==duration
                for t in range(begin,end)}
    compute = span('MXM.E0.Compute')
    assert compute == span('MXM.W0.Compute')
    with (out/'runtime_icu_programs/native_mxm_runs.csv').open(newline='') as f:
        runs = [r for r in csv.DictReader(f) if r['stream']=='compute']
    units = {r['unit'] for r in runs}
    assert len(units)==2
    for unit in units:
        issued = {origin+int(r['start'])+i*int(r['interval']) for r in runs
                  if r['unit']==unit for i in range(int(r['count']))}
        assert issued == compute, 'MXM ICU/trace launch mismatch'
    kqt = span('MXM.E0.Compute', width)
    context = {t for first,last in intervals for t in range(first,last)}
    first_pv = min(compute-kqt)
    before_pv = {t for t in kqt if t < first_pv}
    taps = span('MEM.W.WriteTap') | span('MEM.E.WriteTap')
    vxm = span('VXM.CommandBusy')
    return dict(kqt_kv_tap_cycles=len(before_pv & taps),
                kqt_context_cycles=len(kqt & context & vxm),
                mxm_vxm_command_cycles=len(compute & vxm),
                neither_cycles=timing['invocation_cycles']-len(compute | vxm))


def check_window_ports(out, commands, tiles, keys):
    """Match the symbolic scale-chain allocation to the executed ICU program."""
    plan = (out / 'symbolic.plan.mlir').read_text()
    assert plan.count('max_inputs_per_issue = 2 : i64') == tiles
    planned = Counter()
    for line in plan.splitlines():
        if 'role = "direct_score_scale"' in line:
            planned[int(re.search(r'\bchains = (\d+)', line)[1])] += 1
    issued = Counter()
    for c in commands:
        if c['Q0'] != '35' or c['flags'] != '6':
            continue
        mask = int(c['active_mask'])
        if mask in (15, 255):
            chains = mask.bit_count() // 2
            assert int(c['repeat']) * chains == keys
            assert all(c[f'Q{q}'] == '35' for q in range(0, 2 * chains, 2))
            issued[chains] += 1
    assert sum(planned.values()) == tiles and planned == issued, (planned, issued)


def check_window_chains(out, commands, timing, tiles, keys, tile):
    """Cross-check the direct handoffs against issued resident instructions."""
    plan = (out/'symbolic.plan.mlir').read_text()
    groups = keys // tile
    check_window_ports(out, commands, tiles, keys)
    assert plan.count('contract = "read_local_score_stripes"') == tiles*groups
    assert plan.count('role = "pair_max_feedback"') == tiles
    graph = json.loads((out/'graph_plan.json').read_text())
    assert not any(t['phase'].endswith(('.scale', '.probability_bf16'))
                   for t in graph['linker_mem_transports'])
    cold = timing['initial_ingress_cycles']
    with (out/'runtime.pipeline.csv').open(newline='') as f:
        trace = list(csv.DictReader(f))
    def all_starts(resource):
        return {int(r['start']) + i*int(r['inner_interval']) + j*int(r['outer_interval'])
                for r in trace if r['resource']==resource
                for j in range(int(r['outer_count'])) for i in range(int(r['inner_count']))
                if j or i>=int(r['skip_first'])}
    launches = all_starts('VXM.CommandBusy')
    def matches(mask,repeat,opcode):
        found = [c for c in commands if int(c['active_mask'])==mask and int(c['repeat'])==repeat
                 and int(c['Q0'])==opcode and int(c['flags'])==6]
        assert len(found)==tiles, (opcode, found)
        assert all(cold+int(c['accept_cycle']) in launches for c in found)
        return found
    scale = matches((1<<(2*groups))-1,tile,35)
    cast = matches((1<<(2*groups))-1,tile,32)
    exp = matches(0x33,keys//2,2)
    for c in scale+cast:
        assert all(c[f'Q{q}']==c['Q0'] for q in range(0,2*groups,2))
    assert all(c['Q4']=='2' and c['Q1']==c['Q5']=='6' for c in exp)
    return dict(scale_chains=groups,exp_chains=2,cast_chains=groups,
                score_direct_reads=tiles*groups,probability_peer_copies=0,
                max_inputs_per_issue=2, max_repeat=keys//2, ordered_reduction_rows=keys)


def check_context_scale(out, commands, timing, tiles, words_per_side, width):
    # The row scale and its BF16 conversion each have four depth-two
    # chains per side. Verify the executed heads, not just the Plan.
    plan = (out/'symbolic.plan.mlir').read_text()
    assert plan.count('packed_scale_chains = 4 : i64')==tiles
    assert plan.count('coefficient_taps = 4 : i64')==tiles
    blocks = [c for c in commands if int(c['active_mask'])==255 and int(c['repeat'])==words_per_side//4]
    assert len(blocks)==2*tiles
    heads = range(0,8,2)
    origin = timing['initial_ingress_cycles']
    with (out/'runtime.pipeline.csv').open(newline='') as f:
        trace = list(csv.DictReader(f))
    def starts(resource):
        for r in trace:
            if r['resource']!=resource:
                continue
            for j in range(int(r['outer_count'])):
                for i in range(int(r['inner_count'])):
                    if j==0 and i<int(r['skip_first']):
                        continue
                    t=int(r['start'])+j*int(r['outer_interval'])+i*int(r['inner_interval'])
                    yield t, t+int(r['end'])-int(r['start'])
    runs=dict(starts('VXM.CommandBusy'))
    intervals=[]
    arithmetic_ticks=[list(starts(f'VXM.C{i}')) for i in range(0,16,2)]
    for multiply,cast in zip(blocks[::2],blocks[1::2]):
        assert all(int(multiply[f'Q{i}'])==3 and int(cast[f'Q{i}'])==32 for i in heads)
        assert all(int(c['repeat'])*4==words_per_side and int(c['flags'])==6 for c in (multiply,cast))
        start=origin+int(multiply['accept_cycle'])
        convert=origin+int(cast['accept_cycle'])
        assert runs[start]<=convert
        arithmetic=[[t for t,_ in ticks if start<=t<convert] for ticks in arithmetic_ticks]
        assert len(arithmetic[0])*4==words_per_side and all(a==arithmetic[0] for a in arithmetic)
        intervals.append([start,runs[convert]])
    return dict(chains_per_side=4, repeats=words_per_side//4, runtime_intervals=intervals,
                cycles=sum(end-start for start,end in intervals),
                overlap=check_matrix_overlap(out,timing,width,intervals,starts))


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
    parser.add_argument('--batch', type=int, choices=(2, 8, 32, 64),
                        help='Independent one-token requests (default 32 for SWA, 2 for local checks)')
    parser.add_argument('--compiler', type=Path, help='Override only the compiler executable')
    parser.add_argument('--graph-progress', action='store_true', help='Log planning and physical allocation progress')
    parser.add_argument('--output-dir', type=Path)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--cache-only', action='store_true',
                        help='Run only the two ring writes and verify every BF16 cache word')
    scope.add_argument('--kqt-only', action='store_true',
                       help='One B2 K @ Q.T tile from post-RoPE activations, before scaling')
    scope.add_argument('--pv-only', action='store_true',
                       help='B2 probability times value, with a reference probability input')
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--allow-materialized-numerator', action='store_true',
                        help='Allow the old baseline compiler to copy the numerator. Use a separate --output-dir.')
    checks.add_argument('--require-direct-row-scale', type=Path, metavar='CONTROL_GRAPH_PLAN',
                        help='Also report pre-change transfers from a same-fixture baseline run')
    args = parser.parse_args()
    size=args.batch or (2 if args.kqt_only or args.pv_only or args.cache_only else 32)
    if size!=2 and (args.kqt_only or args.pv_only):
        parser.error('Isolated MXM tile tests use one request per hemisphere (--batch 2)')
    default_out = (results/'deepseek_v41_decode_cmodel_check'/f'swa_batch{size}' if size>=32
                   else results/f'deepseek_v41_flash_layer0_swa_batch{size}_decode')
    out = (args.output_dir or default_out).resolve()
    if args.cache_only:
        out = out/'kv_ring'
    if args.kqt_only:
        out = out/'kqt'
    if args.pv_only:
        out = out/'pv'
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
    # Distinct real post-RoPE windows. The second set uses the opposite
    # signs on Q and KV so each request has a distinguishable context.
    positions=127+np.arange(size)%32
    signs=np.where((np.arange(size)+np.arange(size)//32)%2,-1,1).astype('f4')
    queries=(q_source[positions]*signs[:,None,None])[:,None]
    histories=[sign*kv_source[:p] for p,sign in zip(positions,signs)]
    current=kv_source[positions]*signs[:,None]
    cache=np.full((size,128,512),17.0,'f4')
    for i,(p,h) in enumerate(zip(positions,histories)):
        cache[i,np.arange(max(0,p-128),p)%128]=h[-128:]
    pos=positions[None].astype('f4')
    model=Model(out,False)
    if args.kqt_only or args.pv_only:
        keys=np.stack([np.concatenate([history[-31:],cur[None]]) for history,cur in zip(histories,current)])
        q=queries[:,0,:32].copy()
        if args.pv_only:
            # Standalone PV consumes the online-softmax numerator for one tile.
            scores=(q@keys.swapaxes(1,2))*np.float32(512**-.5)
            p=np.exp(scores-scores.max(axis=-1,keepdims=True))
            prob=model.input('prob',p)
            value=model.input('value',keys[:,:,:64].copy())
            result=model.op('pv','batch_matmul',[prob,value],(2,32,64),'transpose_rhs=false,role="pv"','f32')
            model.write([result])
            return run_case(build,out,config,args,keys,histories,current,q,pos,32,sinks)
        k_name=model.input('k',keys)
        q_name=model.input('q',q)
        dots=model.op('dots','batch_matmul',[k_name,q_name],(2,32,32),'transpose_rhs=true,role="qk"','f32')
        model.write([dots])
        return run_case(build,out,config,args,keys,histories,current,q,pos,32,sinks)
    if not args.cache_only:
        model.input('q',queries)
    model.input('old',cache.reshape(size*128,512))
    if not args.cache_only:
        model.input('position',pos,'f32')
    state='old'
    for batch in range(size):
        new=model.input('new'+str(batch),current[batch:batch+1])
        slot=int(pos[0,batch])%128
        state=model.op('cache'+str(batch),'update_rows',[state,new],(size*128,512),
                       f'offset={128*batch+slot}:i64',generic=True)
    if args.cache_only:
        model.write([state],native_output_pieces=size>2)
    else:
        write_attention(model, state, heads, sinks, size)
    run_case(build, out, config, args, cache, histories, current, queries, pos, heads, sinks)


def write_attention(model, state, heads, sinks, size=2):
    kv=model.reshape('resident',state,(size,128,1,512))
    # Each visible ring now contains exactly the 128 causal keys. Physical
    # key order is immaterial for one post-RoPE query sharing the same K/V.
    y=model.op('swa','dense_attention',['q',kv,kv],(size,1,heads,512),
               f'scale={512**-.5:.12g}:f32,causal=false,query_position=0:i64,attention_sinks=array<f32:'+
               ','.join(f'{v:.9e}' for v in sinks)+'>')
    next_pos=model.op('next_position','vector_alu',['position','position'],(1,size),
                      'kind="add",reduce=false,use_immediate=true,immediate=1.0:f32','f32')
    model.write([model.reshape('context',y,(size,heads*512)),state,next_pos],
                vxm_output_each=True,vxm_rne_boundaries=True,native_output_pieces=size>2)


def resident_utilization(out, config, logical_macs=0, *, conversion_only=False):
    """Single resident invocation, including ingress and excluding diagnostics."""
    timing = trace_times(out/'runtime.pipeline.csv')
    stats = dict((k,int(v)) for k,v in re.findall(r'(\w+)=(\d+)',(out/'execution.log').read_text().splitlines()[-1]))
    assert stats['weight_page_runtime_wait_cycles']==0 and stats['host_operations']==0
    target = json.loads(config.read_text())
    units = target['topology']['hemispheres']*target['throughput']['mxms_per_hemisphere']
    slots = target['vxm']['alus']
    mxm = vxm = 0
    invocations = []
    with (out/'runtime.pipeline.csv').open(newline='') as trace:
        for row in csv.DictReader(trace):
            resource = row['resource']
            count = int(row['inner_count'])*int(row['outer_count'])-int(row['skip_first'])
            busy = (int(row['end'])-int(row['start']))*count
            if resource=='Session.Invocation':
                assert count==1
                invocations.append((int(row['start']),int(row['end'])))
            elif re.fullmatch(r'VXM\.C\d+',resource) and 'native arithmetic' in row['detail']:
                vxm += busy
            elif resource.startswith('MXM.') and resource.endswith('.Compute'):
                mxm += busy
    assert len(invocations)==1 and (vxm==0 if conversion_only else vxm>0)
    start,end = invocations[0]
    util = dict(mxm_units=units,vxm_slots=slots,mxm_busy_slot_cycles=mxm,
                vxm_busy_slot_cycles=vxm,logical_macs=logical_macs)
    for key,cycles in [('cold',timing['cold_cycles_through_compute']),('net',end-start)]:
        util[key] = dict(start=end-cycles,end_exclusive=end,cycles=cycles,
                         mxm=mxm/(units*cycles),vxm=vxm/(slots*cycles),
                         effective_mac=logical_macs/(units*cycles*32*32))
    return dict(timing=timing,utilization=util,runtime=stats)


def check_outputs(report, paths, queries, cache, histories, current, pos, sinks):
    size=len(histories)
    heads=queries.shape[2]
    actual=read_bf16(paths[0],(size,heads,512))
    ring=read_bf16(paths[1],cache.shape)
    next_pos=np.fromfile(paths[2],'<f4')
    np.testing.assert_array_equal(next_pos,pos.ravel()+1)
    report['next_positions']=next_pos.tolist()
    report['requests']=[]
    for b in range(size):
        sequence=np.vstack((histories[b],current[b]))
        chronological=sequence[-128:]
        expected=np.roll(chronological,len(sequence)%128,axis=0)
        np.testing.assert_array_equal(ring[b].view('u4'),expected.view('u4'))
        gold=reference(queries[b],chronological,sinks,causal=False)[0]
        score=metrics(actual[b],gold)
        report['requests'].append(score)
        if len(sequence)==129:
            stale=reference(queries[b],sequence,sinks,causal=False)[0]
            report['retain_evicted_token_relative_l2']=metrics(stale,gold)['relative_l2']
            assert report['retain_evicted_token_relative_l2']>.01
    report['checked_kv_words']=int(ring.size)
    report['numerical_passed']=all(s['finite'] and s['relative_l2']<.01 and s['cosine']>.9999
                                   for s in report['requests'])


def verify_task_run(out, build, config, report, env, queries, cache, histories, current, pos, sinks,
                    *, physical=None):
    """Verify the package as one batch. Keep each actual loaded image and check its launches."""
    physical = physical or out/'tasks'
    manifest = json.loads((out/'tasks/manifest.json').read_text())
    assert manifest and json.loads((out/'replay/manifest.json').read_text()) == manifest
    graph = json.loads((physical/'graph_plan.json').read_text())
    assert graph == json.loads((out/'replay/graph_plan.json').read_text())
    assert not any(t['phase'].endswith(('.scale', '.probability_bf16')) or
                   t['reason']=='graph_result_export' for t in graph['linker_mem_transports'])
    copies=[t for t in graph['linker_mem_transports'] if t['phase'].endswith('.kv_rows')]
    reads=sum(t['vectors'] for t in copies)
    target=json.loads(config.read_text())
    tile=target['topology']['tiles_per_slice']*target['topology']['lanes_per_tile']
    words=cache.size//tile
    report['kv_transport']=dict(kv_word_reads=reads, logical_words=words,
                                single_read_passed=reads<=words,
                                fallback_regions=sorted({t['phase'] for t in copies if not t['local_tap']}))
    assert all(t['weight_page_uses']==0 for t in manifest)
    log=(out/'tasks_run.log').read_text()
    completed = [line for line in log.splitlines() if line.startswith('completed task ')]
    assert len(completed)==len(manifest)
    stats = [dict((k,int(v)) for k,v in re.findall(r'(\w+)=(\d+)',line)) for line in completed]
    assert all(s['device_copies']==s['host_operations']==0 for s in stats)
    assert all(s['host_downloads']==0 for s in stats[:-1])
    assert all(s['host_uploads']==stats[0]['host_uploads'] for s in stats)
    report.update(runtime=stats[-1], device_tasks=len(manifest))
    # The package adds live SRAM aliases to the binding table. The original
    # per-task command images must agree before those bindings are attached.
    for t in manifest:
        assert (out/'tasks'/t['image']).read_bytes()==(out/'replay'/t['image']).read_bytes()
    report['identical_plan_replay']=True
    timing=trace_times(out/'runtime.pipeline.csv')
    invocations=[]
    busy=arithmetic=0
    issued={'VXM.CommandBusy':[], 'MXM.E0.Compute':[], 'MXM.W0.Compute':[],
            'SXM.E.Transpose':[], 'SXM.W.Transpose':[]}
    vxm_windows=[]
    with (out/'runtime.pipeline.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            a,z=int(r['start']),int(r['end'])
            name=r['resource']
            inner,outer,skip=(int(r[k]) for k in ('inner_count','outer_count','skip_first'))
            cost=(z-a)*(inner*outer-skip)
            if name=='Session.Invocation':
                assert inner*outer==1
                invocations.append((a,z))
            if name in issued:
                for i in range(outer):
                    for j in range(skip if i==0 else 0,inner):
                        t=a+i*int(r['outer_interval'])+j*int(r['inner_interval'])
                        if name=='VXM.CommandBusy':
                            vxm_windows.append((t,t+z-a))
                        issued[name].extend(range(t,t+z-a) if name.startswith('MXM.') else [t])
            if name.startswith('MXM.') and name.endswith('.Compute'):
                busy+=cost
            if re.fullmatch(r'VXM\.C\d+',name) and 'native arithmetic' in r['detail']:
                arithmetic+=cost
            assert name!='ICU.Reload', 'unexpected in-task reload'
    invocations.sort()
    assert len(invocations)==len(manifest)
    assert all(left[1]<=right[0] for left,right in zip(invocations,invocations[1:]))
    net=sum(z-a for a,z in invocations)
    end=invocations[-1][1]
    cold=timing['cold_cycles_through_compute']
    timing.update(invocation_cycles=net,invocations=invocations,
                  between_tasks=end-invocations[0][0]-net)
    units=target['topology']['hemispheres']*target['throughput']['mxms_per_hemisphere']
    slots=target['vxm']['alus']
    macs=2*queries.size*cache.shape[1]
    assert busy*tile*tile==macs
    util=dict(mxm_units=units, vxm_slots=slots, mxm_busy_slot_cycles=busy,
              vxm_busy_slot_cycles=arithmetic,logical_macs=macs)
    for key,start,cycles in [('cold',end-cold,cold),('net',invocations[0][0],net)]:
        util[key]=dict(start=start,end_exclusive=end,cycles=cycles,mxm=busy/(units*cycles),
                       vxm=arithmetic/(slots*cycles),effective_mac=macs/(units*cycles*tile*tile))
    report.update(timing=timing, utilization=util, performance_budget=runtime_budget(timing,util,len(histories)))
    check_outputs(report, [out/f'output{i}.bin' for i in range(3)],queries,cache,histories,current,pos,sinks)
    expected={k:[] for k in issued}
    commands=[]
    local_launches = {side: [] for side in ('E','W')}
    for i,((start,stop),part) in enumerate(zip(invocations,manifest)):
        task=out/f'task{i}'
        programs=task/'runtime_icu_programs'
        run([build/'runtime/ftlpu_icu_program_export.exe',task/'actual.runtime.ftlpu',programs,
             '--pre-execution-dir',task/'actual.pre_execution','--compute-imem-segments'],task/'export.log',env)
        check_icu_export(programs)
        with (programs/'native_mxm_runs.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        units_used=sorted({r['unit'] for r in rows},key=int)
        assert len(units_used)==units
        for unit,name in zip(units_used,['MXM.E0.Compute','MXM.W0.Compute']):
            for r in rows:
                if r['unit']==unit and r['stream']=='compute':
                    expected[name].extend(start+int(r['start'])+j*int(r['interval']) for j in range(int(r['count'])))
        for side in ('E','W'):
            with (programs/f'sxm_transpose_{side}.icu.csv').open(newline='') as f:
                sxm=csv.DictReader(line for line in f if not line.startswith('#'))
                cycles = [int(row['start_cycle']) for row in sxm
                          if row['phase']=='execution' and row['opcode']=='SXM_TRANSPOSE_MACRO']
                expected[f'SXM.{side}.Transpose'].extend(start+t for t in cycles)
                offset = part['schedule_start'] - part['added_launch_cycles']
                local_launches[side].extend(offset+t for t in cycles)
        with (programs/'vxm_program.csv').open(newline='') as f:
            runs=list(csv.DictReader(f))
        assert len(runs)==part['vxm_commands']
        commands.extend(runs)
        expected['VXM.CommandBusy'].extend(start+int(r['accept_cycle']) for r in runs)
    for name,ticks in issued.items():
        assert sorted(ticks)==sorted(expected[name]), f'{name} actual issue cycles differ from ICU images'
    # Command occupancy includes non-arithmetic commands. It is a diagnostic,
    # never a substitute for the valid ALU slots in the utilization metric.
    assert sorted(issued['MXM.E0.Compute'])==sorted(issued['MXM.W0.Compute'])
    occupied=np.zeros(end,dtype=bool)
    for a,z in vxm_windows:
        occupied[a:z]=True
    overlap=int(occupied[issued['MXM.E0.Compute']].sum())
    report['mxm_vxm_command_overlap_cycles']=overlap
    report['matched_runtime_issues']=True
    report['value_fifo'] = check_paired_transposes(out, graph, cache.shape, tile, local_launches)
    report['sxm_transpose_launches']={side:len(issued[f'SXM.{side}.Transpose']) for side in ('E','W')}
    report['vxm_commands']=len(commands)
    report['direct_row_scale']=check_direct_row_scale(physical/'graph_plan.json',None,0,
        window=(len(histories)//units*(queries.shape[2]//tile),cache.shape[1],queries.shape[-1],tile,commands))
    check_window_ports(out, commands, len(histories)//units*(queries.shape[2]//tile), cache.shape[1])
    assert report['numerical_passed'], 'at least one request failed the original context limits'
    # Preserve the actual trace for diagnosis even if the budget fails.
    from runpy import run_path
    tools = Path(__file__).resolve().parents[2]/'tools'
    render = run_path(str(tools/'run_dense_pipelines.py'))['embedded_viewer']
    render(tools/'pipeline_viewer',out/'runtime.pipeline.csv',out/'pipeline.html',out.name)
    budget=report['performance_budget']
    if not budget['passed']:
        raise ValueError(f"SWA batch{len(histories)} performance target unmet: {net} cycles, "
                         f"MXM {budget['actual_mxm']:.2%}, target 50% in {budget['max_net_cycles']} cycles")
    assert report['kv_transport']['single_read_passed'], report['kv_transport']
    report.update(status='passed')


def run_case(build, out, config, args, cache, histories, current, queries, pos, heads, sinks):
    root = Path(__file__).resolve().parents[2]
    size=len(histories)
    report=dict(status='compiling',scope='post-RoPE layer-0 SWA alone',batch=size,heads=heads,
                q_len=1,prior_positions=pos.ravel().tolist(),ring_capacity=128,static_write_slots=(pos.ravel().astype(int)%128).tolist(),
                limits=dict(relative_l2=.01,cosine=.9999),revision=REVISION,
                fixture='Post-RoPE Q and KV at positions 127+i%32, negated when (i+i//32) is odd',
                readback='All complete 128x512 BF16 updated caches, positions and contexts')
    summary=out/'summary.json'
    if args.kqt_only:
        report=dict(status='compiling',scope='B2 layer-0 post-RoPE K @ Q.T, first 32 query heads, latest 32 keys',
                    q_len=1,positions=[127,128],inputs='two [2,32,512] BF16 tensors',output='[2,32,32] FP32',
                    limits=dict(relative_l2=1e-6),revision=REVISION,persistent_state='none')
    if args.pv_only:
        report=dict(status='compiling',scope='B2 layer-0 isolated PV, reference probability input, latest 32 keys',
                    q_len=1,positions=[127,128],inputs='BF16 [2,32,32] P, [2,32,64] V',output='[2,32,64] FP32',
                    limits=dict(relative_l2=1e-6),revision=REVISION,persistent_state='none')
    if args.cache_only:
        report.update(scope=f'B{size} BF16 static-slot KV ring updates only',
                      readback='All complete BF16 ring images', limits={'mismatched_words': 0})
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='fifo')
    if args.graph_progress:
        env['FTLPU_GRAPH_PROGRESS']='1'
    try:
        summary.write_text(json.dumps(report,indent=2))
        compile_kernel = [args.compiler or build/'compiler/ftlpu-compile.exe', '--input', out/'kernel.mlir',
                          '--input-stage', 'kernel', '--target-config', config,
                          '--require-resolved-handoffs', '--icu-compression', 'raw-macro']
        # The compiler also writes plan.mlir when binding the graph. Keep its
        # saved input separate so that replay cannot overwrite the first stage.
        plan = out/'symbolic.plan.mlir'
        run([*compile_kernel, '--emit-plan', '--output', plan], out/'plan.log', env)
        if size>2 and not args.cache_only:
            # Submit the complete graph. Only the compiler selects device
            # task boundaries and persistent SRAM aliases.
            tasks=out/'tasks'
            run([*compile_kernel,'--emit-device-tasks','--device-task-inputs',tasks/'inputs.txt',
                 '--output',tasks/'manifest.json'],out/'tasks.log',env)
            run([*compile_kernel,'--input-plan',plan,'--emit-device-tasks',
                 '--output',out/'replay/manifest.json'],out/'tasks_replay.log',env)
            report.update(status='executing')
            summary.write_text(json.dumps(report,indent=2))
            run([build/'runtime/resident_stage_pair_runner.exe','--package',tasks/'model.ftlpum',
                 tasks/'inputs.txt',out],out/'tasks_run.log',env)
            verify_task_run(out,build,config,report,env,queries,cache,histories,current,pos,sinks)
            return
        if not args.cache_only:
            run([*compile_kernel, '--output', out/'oneshot.ftlpu'], out/'oneshot.log', env)
        run([*compile_kernel, '--input-plan', plan, '--output', out/'program.ftlpu'], out/'compile.log', env)
        report['status']='executing'
        summary.write_text(json.dumps(report,indent=2))
        run([build/'runtime/compiled_stage_file_runner.exe',out/'program.ftlpu',out/'inputs.txt',
             out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        run([build/'runtime/ftlpu_icu_program_export.exe',out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
             '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        check_icu_export(out/'runtime_icu_programs', require_mxm=not args.cache_only)
        if args.kqt_only or args.pv_only:
            verify_native_product(out,config,report,args.pv_only)
            summary.write_text(json.dumps(report,indent=2))
            run(['node',root/'tools/pipeline_viewer/validate_runtime_csv.cjs',out],out/'pipeline_parser.log',env)
            return
        if args.cache_only:
            ring=read_bf16(out/'actual.0.bin',cache.shape)
            for batch in range(len(histories)):
                expected=cache[batch].copy()
                expected[int(pos[0,batch])%expected.shape[0]]=current[batch]
                np.testing.assert_array_equal(ring[batch].view('u4'), expected.view('u4'))
            stats = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', (out/'execution.log').read_text().splitlines()[-1])}
            assert stats['host_operations'] == 0
            report.update(status='passed',checked_cache_words=int(ring.size),mismatched_words=0,
                          runtime=stats,timing=trace_times(out/'runtime.pipeline.csv'))
            summary.write_text(json.dumps(report,indent=2))
            run(['node',root/'tools/pipeline_viewer/validate_runtime_csv.cjs',out],out/'pipeline_parser.log',env)
            trace = json.loads((out/'pipeline_parser_validation.json').read_text())
            assert not any(r.startswith(('VXM.', 'MXM.')) for r in trace['resources'])
            assert stats['weight_page_runtime_wait_cycles'] == 0
            target = json.loads(config.read_text())
            mxms = target['topology']['hemispheres'] * target['throughput']['mxms_per_hemisphere']
            report['utilization'] = dict(mxm_units=mxms, vxm_slots=target['vxm']['alus'], mxm_busy_slot_cycles=0,
                vxm_busy_slot_cycles=0, including_external_cycles=report['timing']['cold_cycles_through_compute'],
                excluding_external_wait_cycles=report['timing']['invocation_cycles'])
            return
        report.update(resident_utilization(out,config,2*queries.size*cache.shape[1]))
        image=(out/'program.ftlpu').read_bytes()
        assert image==(out/'oneshot.ftlpu').read_bytes()==(out/'actual.runtime.ftlpu').read_bytes()
        report['identical_program_sha256']=hashlib.sha256(image).hexdigest()
        with (out/'runtime_icu_programs'/'vxm_program.csv').open(newline='') as f:
            commands=list(csv.DictReader(f))
        report['vxm_commands']=len(commands)
        assert {int(c['flags']) for c in commands}=={3,6}
        check_outputs(report, [out/f'actual.{i}.bin' for i in range(3)],queries,cache,histories,current,pos,sinks)
        if not args.allow_materialized_numerator:
            topology = json.loads(config.read_text())['topology']
            tile = topology['tiles_per_slice'] * topology['lanes_per_tile']
            batch, query_tokens, query_heads, _ = queries.shape
            query_tiles = ceil(batch / topology['hemispheres']) * ceil(query_tokens * query_heads / tile)
            expected_updates = query_tiles * (ceil(cache.shape[1] / tile) - 1)
            assert report['utilization']['mxm_busy_slot_cycles'] * tile**2 == 2*queries.size*cache.shape[1]
            report['direct_row_scale'] = check_direct_row_scale(out/'graph_plan.json', args.require_direct_row_scale,
                expected_updates, window=(query_tiles, cache.shape[1], queries.shape[-1], tile, commands))
            if report['direct_row_scale']['strategy']=='resident_window':
                report['kv_transport'] = check_kv_reads(out, cache.size // tile)
                report['value_fifo'] = check_shared_value_fifo(out, report['timing'], cache.shape, tile)
                report['context_scale'] = check_context_scale(out, commands, report['timing'],
                    query_tiles, queries.size//(query_tiles*topology['hemispheres']*tile), queries.shape[-1])
                report['softmax'] = check_window_chains(out, commands, report['timing'],
                                                        query_tiles, cache.shape[1], tile)
            # As with multi-image batches, keep the actual issue trace
            # available for optimization when only the MXM budget fails.
            from runpy import run_path
            tools = root/'tools'
            render = run_path(str(tools/'run_dense_pipelines.py'))['embedded_viewer']
            render(tools/'pipeline_viewer',out/'runtime.pipeline.csv',out/'pipeline.html',out.name)
            budget=runtime_budget(report['timing'],report['utilization'],size)
            report['performance_budget']=budget
            if not budget['passed']:
                raise ValueError(f"SWA batch{size} performance target unmet: {budget['actual_net_cycles']} cycles, "
                                 f"MXM {budget['actual_mxm']:.2%}, target 50% in {budget['max_net_cycles']} cycles")
        assert report['numerical_passed'],report['requests']
        report.update(status='passed')
        summary.write_text(json.dumps(report,indent=2))
        run(['node',root/'tools/pipeline_viewer/validate_runtime_csv.cjs',out],out/'pipeline_parser.log',env)
    except Exception as exc:
        report.update(status='failed',error=str(exc))
        raise
    finally:
        summary.write_text(json.dumps(report,indent=2))


def verify_native_product(out,config,report,pv):
    images=[(out/name).read_bytes() for name in ('oneshot.ftlpu','program.ftlpu','actual.runtime.ftlpu')]
    assert images[0]==images[1]==images[2], 'one-shot, replay and executed image disagree'
    report['identical_program_sha256']=hashlib.sha256(images[0]).hexdigest()
    with (out/'runtime_icu_programs'/'native_mxm_runs.csv').open(newline='') as stream:
        runs=list(csv.DictReader(stream))
    assert {row['stream'] for row in runs}=={'load','dequant','compute','backend'}
    physical_units=sorted({int(row['unit']) for row in runs})
    assert len(physical_units)==2
    for unit in physical_units:
        def edges(kind):
            return sorted((int(r['start']),int(r['count']),int(r['command_word'])) for r in runs
                          if int(r['unit'])==unit and r['stream']==kind and int(r['interval'])==1)
        loads,raw,compute=map(edges,('load','dequant','compute'))
        assert len(loads)==len(raw)==len(compute)==(2 if pv else 16)
        for index,((start,count,word),ingress,cm) in enumerate(zip(loads,raw,compute)):
            assert count==1 and ingress==(start,32,6)
            assert cm[0]==start+32+5-1 and cm[1]==32 and (cm[2]&1)==((word>>1)&1)
            if index:
                assert start==loads[index-1][0]+32
    report['raw_bf16_weight_vectors']=sum(int(r['count']) for r in runs if r['stream']=='dequant')
    if pv:
        left=read_bf16(out/'prob.bin',(2,32,32)).astype('f8')
        right=read_bf16(out/'value.bin',(2,32,64)).astype('f8')
    else:
        left=read_bf16(out/'k.bin',(2,32,512)).astype('f8')
        right=read_bf16(out/'q.bin',(2,32,512)).astype('f8').swapaxes(-2,-1)
    ref=left @ right
    actual=np.fromfile(out/'actual.0.bin','<f4').reshape(ref.shape)
    error=float(np.linalg.norm(actual-ref)/np.linalg.norm(ref))
    report.update(relative_l2=error,max_abs=float(np.abs(actual-ref).max()))
    assert np.isfinite(actual).all() and error < report['limits']['relative_l2'],error
    stats={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',(out/'execution.log').read_text().splitlines()[-1])}
    assert stats['host_operations']==0 and stats['weight_page_runtime_wait_cycles']==0
    timing=trace_times(out/'runtime.pipeline.csv')
    target=json.loads(config.read_text())
    units=target['topology']['hemispheres']*target['throughput']['mxms_per_hemisphere']
    busy=0
    with (out/'runtime.pipeline.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            resource=row['resource']
            assert not resource.startswith(('VXM.','SXM.')),resource
            if resource.startswith('MXM.') and resource.endswith('.Compute'):
                busy+=(int(row['end'])-int(row['start']))*(
                    int(row['inner_count'])*int(row['outer_count'])-int(row['skip_first']))
    macs=int(ref.size*left.shape[-1])
    assert busy==macs//(32*32),busy
    util=dict(mxm_units=units,vxm_slots=target['vxm']['alus'],mxm_busy_slot_cycles=busy,
              vxm_busy_slot_cycles=0,logical_macs=macs)
    for key,cycles in [('cold',timing['cold_cycles_through_compute']),('net',timing['invocation_cycles'])]:
        util[key]=dict(cycles=cycles,mxm=busy/(cycles*units),vxm=0,effective_mac=macs/(cycles*units*32*32))
    report.update(status='passed',runtime=stats,timing=timing,utilization=util)


if __name__=='__main__':
    main()
