"""Explain every cycle without an MXM Compute or a useful VXM slot in a raw-macro trace."""
import argparse
import csv
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from lpu32_trace_utilization import measure, vxm_bypass

UNITS = ['MXM.E0.Compute', 'MXM.W0.Compute'] + [f'VXM.C{i}' for i in range(8)]
FLAGS = {k: 1 << i for i, k in enumerate((
    'invocation', 'page_wait', 'imem', 'host_input', 'host_output', 'c2c',
    'sxm', 'mxm_aux', 'vxm_bypass', 'mem', 'sync', 'other', 'diagnostic'))}
PRIORITY = ['between_invocations', 'page_wait', 'imem', 'sxm', 'mxm_aux',
            'vxm_bypass', 'mem', 'c2c', 'sync', 'other', 'unattributed']


def resource(name, detail):
    if name in UNITS:
        if name.startswith('VXM.') and vxm_bypass(detail):
            return 'vxm_bypass'
        return name
    if name.startswith(('MXM.', 'VXM.')):
        if name.endswith(('.Load', '.Dequant')):
            return 'mxm_aux'
        raise ValueError(f'Unknown FU {name}')
    if name == 'Session.Invocation':
        return 'invocation'
    if name == 'ICU.PageReadyWait':
        return 'page_wait'
    if name.startswith('ICU.') and ('imem' in name.lower() or 'reload' in name.lower()):
        return 'imem'
    if name in ('C2C.HostInput', 'C2C.HostOutput'):
        return 'host_input' if name.endswith('Input') else 'host_output'
    if name.startswith(('C2C.', 'SR.')):
        return 'c2c'
    if name.startswith('SXM.'):
        return 'sxm'
    if 'sync' in name.lower():
        return 'sync'
    if name.startswith('MEM.'):
        return 'mem'
    return 'other'


def mark(array, a, b, n, step, outer, pitch, skip):
    """Set the union of a compressed CSV event, including overlapping strides."""
    width = b - a
    if min(width, n, outer) < 1 or min(a, step, pitch) < 0 or b+(n-1)*step+(outer-1)*pitch > len(array):
        raise ValueError(f'Invalid repeat domain {(a,b,n,step,outer,pitch)}')
    # A common trace encoding represents a 1D train using its outer dimension.
    if n == 1:
        n, step, outer, pitch = outer, pitch, 1, 0
    for j in range(outer):
        first = int(skip and j == 0)
        if first == n:
            continue
        offset = a+j*pitch
        lo, hi = offset+first*step, offset+(n-1)*step+width
        if step <= width or n-first == 1:
            array[lo:hi] = 1
        else:
            window = np.lib.stride_tricks.as_strided(array[lo:hi], shape=(n-first,width),
                                                     strides=(step,1), writeable=True)
            window[:] = 1


def spans(array):
    edges = np.r_[0, np.flatnonzero(array[1:] != array[:-1])+1, len(array)]
    return zip(edges[:-1], edges[1:])


def inspect_stage(trace, stage, start, length, stats, ranges, activities):
    ready = stats['period_cycles']
    masks = {k: np.zeros(length, np.uint8) for k in [*UNITS, *FLAGS]}
    with trace.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            kind = resource(row['resource'], row['detail'])
            a,b,n,step,outer,pitch,skip = (int(row[k]) for k in
                ('start','end','inner_count','inner_interval','outer_count','outer_interval','skip_first'))
            mark(masks[kind],a,b,n,step,outer,pitch,skip)
    active = {}
    busy = np.zeros(length, np.uint8)
    for k in UNITS:
        active[k] = int(masks[k][:ready].sum())
        if stats['active'][k] != active[k]:
            raise ValueError(f'{trace} {k} active {active[k]} vs {stats["active"][k]}')
        busy |= masks[k]
    if busy[ready:].any():
        raise ValueError(f'Compute after reported output-ready in {trace}')
    masks['diagnostic'][ready:] = 1
    evidence = np.zeros(length,np.uint16)
    for k,bit in FLAGS.items():
        evidence |= masks[k].astype(np.uint16)*bit
    primary = np.full(length,len(PRIORITY)-1,np.uint8)
    for i in reversed(range(1,len(PRIORITY)-1)):
        primary[masks[PRIORITY[i]]!=0] = i
    primary[masks['invocation']==0] = 0
    idle = busy==0
    hist = np.bincount(primary[:ready][idle[:ready]], minlength=len(PRIORITY))
    codes = evidence.astype(np.uint32)*32+primary
    codes[~idle] = 0xffffffff
    logical_gaps = 0
    for a,b in spans(busy):
        if idle[a]:
            ranges.writerow([stage,start+a,start+b,b-a,max(0,min(b,ready)-a)])
            logical_gaps += int(a<ready)
    for a,b in spans(codes):
        if idle[a]:
            activities.writerow([stage,start+a,start+b,b-a,
                'diagnostic' if a>=ready else PRIORITY[primary[a]],int(evidence[a])])
    return dict(start=start,ready_end=start+ready,trace_end=start+length,
                period=ready,idle=int(hist.sum()),diagnostic=length-ready,diagnostic_idle=length-ready,
                idle_spans=logical_gaps,active=active,observed=dict(zip(PRIORITY,map(int,hist))))


def audit(folder, output):
    summary_path = folder/'summary.json'
    report = json.loads(summary_path.read_bytes())
    if report['status'] != 'passed':
        raise ValueError(f'Execution not accepted at {folder}')
    end = report['timing']['trace_end_exclusive']
    bounds = report.get('stage_intervals', {'program':[0,end]})
    usage_path = folder/'fu_utilization.json'
    usage = json.loads(usage_path.read_bytes()) if usage_path.exists() else measure(folder)
    output.mkdir(parents=True, exist_ok=True)
    stages = {}
    with gzip.open(output/'idle_ranges.csv.gz','wt',newline='',compresslevel=1) as f, \
         gzip.open(output/'idle_activity.csv.gz','wt',newline='',compresslevel=1) as g:
        ranges, activities = csv.writer(f), csv.writer(g)
        ranges.writerow(['stage','start','end_exclusive','cycles','cycles_before_stage_output_ready'])
        activities.writerow(['stage','start','end_exclusive','cycles','primary_observation','activity_bits'])
        prev = 0
        for name,(a,b) in bounds.items():
            assert a == prev < b
            prev = b
            if 'stage_intervals' in report:
                directory = Path(report['icu'][name]).parent
                stats = usage['stages'][name]
            else:
                directory,stats = folder,usage
            stages[name] = inspect_stage(directory/'runtime.pipeline.csv',name,a,b-a,stats,ranges,activities)
        assert prev == end
    info = dict(stage=stages,activity_bits=FLAGS,source=str(folder.resolve()),
                summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest())
    (output/'audit.json').write_text(json.dumps(info,indent=2)+'\n')


def explain(folder, cycle):
    """Inspect all simultaneous events at one cycle in the viewer's coordinates."""
    s = json.loads((folder/'summary.json').read_bytes())
    stage = 'program'
    offset = 0
    end = s['timing']['trace_end_exclusive']
    if not 0 <= cycle < end:
        raise ValueError(f'Cycle {cycle} outside [0,{end})')
    if 'stage_intervals' in s:
        stage,(offset,_) = next((k,v) for k,v in s['stage_intervals'].items() if v[0] <= cycle < v[1])
        folder = Path(s['icu'][stage]).parent
    events = []
    with (folder/'runtime.pipeline.csv').open(newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            a,b,n,step,outer,pitch,skip = (int(row[k]) for k in
                ('start','end','inner_count','inner_interval','outer_count','outer_interval','skip_first'))
            delta = cycle-offset-a
            width = b-a
            if delta < 0 or delta >= width+(n-1)*step+(outer-1)*pitch:
                continue
            # Only inspect outer repeats whose inner train brackets the point.
            first = max(0,(delta-width-(n-1)*step)//pitch+1) if pitch else 0
            last = min(outer-1,delta//pitch) if pitch else min(outer-1,1)
            for j in range(first,last+1):
                d = delta-j*pitch
                i = min(n-1,d//step) if step else n-1
                if i >= int(j==0 and bool(skip)) and 0 <= d-i*step < width:
                    events.append(dict(resource=row['resource'],detail=row['detail'],
                                  start=offset+a+j*pitch+i*step,end_exclusive=offset+b+j*pitch+i*step))
                    break
    return dict(stage=stage,cycle=cycle,stage_cycle=cycle-offset,
                both_idle=not any(resource(e['resource'],e['detail']) in UNITS for e in events),
                events=events)


def viewer_overlay(audit_dir, output):
    info = json.loads((audit_dir/'audit.json').read_bytes())
    original = Path(info['source'])/'runtime.pipeline.csv'
    if output.resolve()==original.resolve():
        raise ValueError('Choose a separate annotated CSV; the raw trace is an execution artifact')
    # Preserve the runtime events byte-for-byte. Only the two Audit lanes are derived.
    shutil.copyfile(original,output)
    with gzip.open(audit_dir/'idle_ranges.csv.gz','rt',newline='') as f, output.open('a',newline='') as dst:
        writer=csv.writer(dst)
        for row in csv.DictReader(f):
            a,b=int(row['start']),int(row['end_exclusive'])
            ready=info['stage'][row['stage']]['ready_end']
            for lo,hi,name in ((a,min(ready,b),'BothIdle'),(max(a,ready),b,'DiagnosticReadback')):
                if hi>lo:
                    writer.writerow([lo,hi,'Audit.'+name,row['stage']+' derived from runtime FU issues',
                                     'single',1,0,0,1,0,0,0,'none',0])


def explain_gap(folder, cycle, audit_dir):
    point = explain(folder,cycle)
    if not point['both_idle']:
        return point
    audit_info = json.loads((audit_dir/'audit.json').read_bytes())
    if audit_info['summary_sha256'] != hashlib.sha256((folder/'summary.json').read_bytes()).hexdigest():
        raise ValueError('The interval audit and trace must describe the same run')
    with gzip.open(audit_dir/'idle_ranges.csv.gz','rt',newline='') as f:
        for row in csv.DictReader(f):
            a,b=int(row['start']),int(row['end_exclusive'])
            if a<=cycle<b:
                assert row['stage']==point['stage']
                break
        else:
            raise ValueError('An idle cycle is missing from the interval audit')
    stage=audit_info['stage'][point['stage']]
    adjacent={}
    for key,edge in [('previous',a-1),('next',b)]:
        if stage['start']<=edge<stage['trace_end']:
            issued=[e for e in explain(folder,edge)['events'] if resource(e['resource'],e['detail']) in UNITS]
            assert issued
            adjacent[key]=dict(cycle=edge,issues=issued)
    point.update(idle_range=[a,b],idle_cycles=b-a,adjacent_compute_in_stage=adjacent)
    return point


def core_comparison(case):
    """Compare matched executions of identical ICU programs with different drain policies."""
    paths = [case/'core_drain_control',case/'core_drain_hardware']
    if any(not (d/'audit/audit.json').is_file() for d in paths):
        return None
    def get(directory, name):
        return json.loads((directory/name).read_bytes())
    before,after = (get(d,'audit/audit.json')['stage']['program'] for d in paths)
    left,right = (get(d,'replay_verification.json') for d in paths)
    assert left==right and left['selected_addresses_exact']
    assert before['active']==after['active']
    images = sorted(p.name for p in (paths[0]/'invocation_programs').glob('*.ftlpu'))
    assert images and set(images)=={p.name for p in (paths[1]/'invocation_programs').glob('*.ftlpu')}
    for image in images:
        assert (paths[0]/'invocation_programs'/image).read_bytes()==(paths[1]/'invocation_programs'/image).read_bytes()
    active = before['active']
    geometry = get(paths[1],'summary.json')
    with (paths[1]/'selected_addresses.csv').open(newline='') as f:
        selected_rows = sum(1 for _ in csv.DictReader(f))
    assert selected_rows == get(paths[1],'execution.json')['table_input_rows']
    logical_macs = 2 * geometry['heads'] * geometry['width'] * selected_rows
    def utilization(prefix, slots, period):
        return 100*sum(v for k,v in active.items() if k.startswith(prefix))/(slots*period)
    return dict(layer=case.parent.name,phase=case.name,contexts_exact=len(left['context_sha256']),
                identical_executed_programs=len(images),before_cycles=before['period'],after_cycles=after['period'],
                before_joint_idle=before['idle'],after_joint_idle=after['idle'],cycles_saved=before['period']-after['period'],
                idle_saved=before['idle']-after['idle'],before_mxm_percent=utilization('MXM',2,before['period']),
                after_mxm_percent=utilization('MXM',2,after['period']),before_vxm_percent=utilization('VXM',8,before['period']),
                after_vxm_percent=utilization('VXM',8,after['period']),logical_attention_macs=logical_macs,
                before_useful_mac_percent=100*logical_macs/(2048*before['period']),
                after_useful_mac_percent=100*logical_macs/(2048*after['period']))


def write_matrix(root):
    """Write comparable cold and observed end-to-end windows without hiding handoffs."""
    cases, stages, longest, comparisons, boundaries, drain, updated = [], [], [], [], [], [], []
    stage_comparisons = []
    head_pairs = []
    for audit_path in sorted(root.glob('L*/*/baseline/audit.json')):
        case = audit_path.parent.parent
        ident = dict(layer=case.parent.name, phase=case.name)
        core = core_comparison(case)
        if core is not None:
            drain.append(core)
        head_pair_path=case/'core_heads_result.json'
        if head_pair_path.is_file():
            record=json.loads(head_pair_path.read_bytes())
            if record['same_toolchain_control']:
                previous=json.loads((Path(record['control'])/'audit/audit.json').read_bytes())['stage']['program']
            else:
                previous=json.loads(audit_path.read_bytes())['stage']['core']
            latest=json.loads((Path(record['candidate'])/'audit/audit.json').read_bytes())['stage']['program']
            head_pairs.append(dict(**record,before_final_readback=previous['diagnostic'],after_final_readback=latest['diagnostic']))
        audit_data = json.loads(audit_path.read_bytes())
        data = audit_data['stage']
        src = Path(audit_data['source'])
        if not src.is_absolute() and not src.exists():
            src = Path(__file__).resolve().parents[1] / src
        assert hashlib.sha256((src/'summary.json').read_bytes()).hexdigest() == audit_data['summary_sha256']
        values = list(data.values())
        cold = sum(s['period'] for s in values)
        idle = sum(s['idle'] for s in values)
        ready = values[-1]['ready_end']
        diagnostic = ready-cold
        assert diagnostic == sum(s['diagnostic'] for s in values[:-1])
        mx = sum(sum(n for u,n in s['active'].items() if u.startswith('MXM')) for s in values)
        vx = sum(sum(n for u,n in s['active'].items() if u.startswith('VXM')) for s in values)
        compute_window = json.loads((src/'fu_utilization.json').read_bytes())['compute_window']
        cases.append(dict(**ident, first_input_cycle=values[0]['start'], last_output_ready_exclusive=ready,
                          end_to_end_joint_idle=idle+diagnostic, intermediate_stage_readback=diagnostic,
                          sum_stage_cold=cold, joint_idle_excluding_stage_readback=idle,
                          idle_percent=100*idle/cold, mxm_issue_percent=100*mx/(2*cold),
                          vxm_issue_percent=100*vx/(8*cold), end_to_end_mxm_percent=100*mx/(2*ready),
                          end_to_end_vxm_percent=100*vx/(8*ready), final_readback=values[-1]['diagnostic'],
                          invocation_excluding_page_wait=compute_window['cycles'],
                          compute_window_mxm_percent=100*compute_window['mxm'],
                          compute_window_vxm_percent=100*compute_window['vxm'],
                          intervals=str((case/'baseline/idle_ranges.csv.gz').resolve()),
                          observations=str((case/'baseline/idle_activity.csv.gz').resolve())))
        for name,s in data.items():
            stages.append(dict(**ident,stage=name,start=s['start'],ready_end_exclusive=s['ready_end'],
                end_exclusive=s['trace_end'],cold=s['period'],idle=s['idle'],stage_readback=s['diagnostic'],
                idle_percent=100*s['idle']/s['period'],**s['observed']))
        with gzip.open(case/'baseline/idle_ranges.csv.gz','rt',newline='') as f:
            by_stage = {k: [] for k in data}
            for row in csv.DictReader(f):
                name = row['stage']
                a = int(row['start'])
                b = min(int(row['end_exclusive']),data[name]['ready_end'])
                if b > a:
                    by_stage[name].append((b-a,a,b))
            for name,sp in by_stage.items():
                for size,a,b in sorted(sp,reverse=True)[:5]:
                    longest.append(dict(**ident,stage=name,start=a,end_exclusive=b,cycles=size))
        selected = sorted((r for r in longest if r['layer']==ident['layer'] and r['phase']==ident['phase']),
                          key=lambda r:r['start'])
        for item in selected:
            item.update(dict.fromkeys(PRIORITY,0))
        gaps = {name: dict.fromkeys(('host_input', 'host_output', 'input_and_output',
                                     'other_c2c', 'no_transfer_marker'), 0)
                for name in data}
        cursor = 0
        with gzip.open(case/'baseline/idle_activity.csv.gz','rt',newline='') as f:
            for row in csv.DictReader(f):
                a,b = int(row['start']),int(row['end_exclusive'])
                if row['primary_observation'] == 'between_invocations':
                    bits = int(row['activity_bits'])
                    host_in, host_out = bits & FLAGS['host_input'], bits & FLAGS['host_output']
                    reason = ('input_and_output' if host_in and host_out else
                              'host_input' if host_in else 'host_output' if host_out else
                              'other_c2c' if bits & FLAGS['c2c'] else 'no_transfer_marker')
                    gaps[row['stage']][reason] += b-a
                while cursor<len(selected) and selected[cursor]['end_exclusive']<=a:
                    cursor+=1
                if cursor==len(selected):
                    continue
                item=selected[cursor]
                overlap=min(item['end_exclusive'],b)-max(item['start'],a)
                if overlap>0:
                    item[row['primary_observation']]+=overlap
        for item in selected:
            assert sum(item[k] for k in PRIORITY)==item['cycles']
        for name, counts in gaps.items():
            outside = sum(counts.values())
            observed = data[name]['observed']
            assert outside == observed['between_invocations']
            boundaries.append(dict(**ident,stage=name,joint_idle=data[name]['idle'],
                                   invocation_active=data[name]['idle']-outside,
                                   outside_invocation=outside,**counts))
        new_audit=case/'optimized/audit/audit.json'
        if new_audit.exists():
            stage_map=json.loads(new_audit.read_bytes())['stage']
            assert list(stage_map)==list(data)
            stages_new=list(stage_map.values())
            summary_new=json.loads((case/'optimized/summary.json').read_bytes())
            assert summary_new['baseline_summary_sha256']==audit_data['summary_sha256']
            period=sum(x['period'] for x in stages_new)
            idle_new=sum(x['idle'] for x in stages_new)
            end_new=stages_new[-1]['ready_end']
            mx_new=sum(v for x in stages_new for k,v in x['active'].items() if k.startswith('MXM'))
            vx_new=sum(v for x in stages_new for k,v in x['active'].items() if k.startswith('VXM'))
            for name, result in stage_map.items():
                before_stage = data[name]
                current_active=result['active']
                stage_comparisons.append(dict(**ident,stage=name,
                    reexecuted=name in summary_new['reexecuted_stages'],
                    after_start=result['start'],after_ready_end_exclusive=result['ready_end'],
                    before_cold=before_stage['period'],after_cold=result['period'],
                    before_joint_idle=before_stage['idle'],after_joint_idle=result['idle'],
                    joint_idle_saved=before_stage['idle']-result['idle'],
                    after_idle_pct=100*result['idle']/result['period'],
                    after_mxm_pct=100*sum(v for k,v in current_active.items() if k.startswith('MXM'))/(2*result['period']),
                    after_vxm_pct=100*sum(v for k,v in current_active.items() if k.startswith('VXM'))/(8*result['period']),
                    after_diagnostic_readback=result['diagnostic'],**result['observed']))
            updated.append(dict(**ident,reexecuted_stages=','.join(summary_new['reexecuted_stages']),
                outputs_checked=len(json.loads((case/'optimized_tail/summary.json').read_bytes())['outputs']),
                archive_outputs_bit_exact=len(summary_new['bit_exact_against_accepted_chain']),
                before_cold=cold,after_cold=period,before_joint_idle=idle,after_joint_idle=idle_new,
                cold_cycles_saved=cold-period,joint_idle_saved=idle-idle_new,
                before_final_output_ready=ready,after_final_output_ready=end_new,
                end_to_end_cycles_saved=ready-end_new,before_e2e_joint_idle=idle+diagnostic,
                after_e2e_joint_idle=idle_new+end_new-period,
                before_mxm_pct=100*mx/(2*cold),after_mxm_pct=100*mx_new/(2*period),
                before_vxm_pct=100*vx/(8*cold),after_vxm_pct=100*vx_new/(8*period),
                final_readback_before=values[-1]['diagnostic'],final_readback_after=stages_new[-1]['diagnostic']))
        candidate_path = case/'optimized_tail/audit/audit.json'
        if not candidate_path.exists() or not new_audit.exists():
            continue
        candidate = json.loads(candidate_path.read_bytes())['stage']['program']
        control_path = case/'control_tail/audit/audit.json'
        control = (json.loads(control_path.read_bytes())['stage']['program'] if control_path.exists()
                   else data['tail'])
        after = json.loads((case/'optimized_tail/summary.json').read_bytes())
        baseline = case/'control_tail' if control_path.exists() else src/'tail'
        before = json.loads((baseline/'summary.json').read_bytes())
        def toolchain(directory):
            signatures = json.loads((directory/'compile_manifest.json').read_bytes())['signatures']
            return {Path(p).name:h for p,h in signatures.items() if p.lower().endswith('.exe')}
        same_tools = toolchain(baseline)==toolchain(case/'optimized_tail')
        common = list(after['outputs'])
        ab = summary_new.get('matched_control_output_comparison' if control_path.exists()
                             else 'archive_output_comparison', {})
        exact = 0
        for i,name in enumerate(common):
            j = list(before['outputs']).index(name)
            identical = ((case/'optimized_tail'/f'actual.{i}.bin').read_bytes() ==
                         (baseline/f'actual.{j}.bin').read_bytes())
            if identical and name in ab and ab[name]['different'] != 0:
                raise ValueError(f'{case}: inconsistent match for {name}')
            if not identical and (not ab.get(name,{}).get('different') or not summary_new.get('independent_device_mix_checks')):
                raise ValueError(f'{case}: unverified difference for {name}')
            exact += identical
        useful_macs = after['input_shape'][0]*(8192*4096+5120*8192+24*4*5120)
        comparisons.append(dict(**ident,control=str(baseline.resolve()),same_toolchain=same_tools,
            outputs_checked=len(common),outputs_bit_exact=exact,
            archive_outputs_bit_exact=len(summary_new['bit_exact_against_accepted_chain']),
            max_ab_relative_l2=max((m['relative_l2'] for m in ab.values()),default=0),
            before_tail_cycles=control['period'],after_tail_cycles=candidate['period'],
            before_joint_idle=control['idle'],after_joint_idle=candidate['idle'],
            cycles_saved=control['period']-candidate['period'],idle_saved=control['idle']-candidate['idle'],
            before_tail_readback=control['diagnostic'],after_tail_readback=candidate['diagnostic'],
            before_mxm_percent=100*sum(v for k,v in control['active'].items() if k.startswith('MXM'))/(2*control['period']),
            after_mxm_percent=100*sum(v for k,v in candidate['active'].items() if k.startswith('MXM'))/(2*candidate['period']),
            before_vxm_percent=100*sum(v for k,v in control['active'].items() if k.startswith('VXM'))/(8*control['period']),
            after_vxm_percent=100*sum(v for k,v in candidate['active'].items() if k.startswith('VXM'))/(8*candidate['period']),
            useful_model_macs=useful_macs,before_useful_mac_percent=100*useful_macs/(2048*control['period']),
            after_useful_mac_percent=100*useful_macs/(2048*candidate['period']),
            max_relative_l2=max(after['metrics'][n]['relative_l2'] for n in common),
            min_cosine=min(after['metrics'][n]['cosine'] for n in common)))
    for name,rows in [('cases',cases),('stages',stages),('longest_gaps',longest),
                      ('boundary_evidence',boundaries),('tail_comparison',comparisons),('core_drain_comparison',drain),
                      ('case_comparison',updated),('stage_comparison',stage_comparisons),
                      ('core_head_pair_comparison',head_pairs)]:
        if rows:
            with (root/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
                w = csv.DictWriter(f,list(rows[0]))
                w.writeheader()
                w.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--matrix',action='store_true',help='summarize the L*/<phase>/baseline audit tree')
    parser.add_argument('--cycle',type=int,help='show hardware events, including their PCs, at a viewer cycle')
    parser.add_argument('--audit-dir',type=Path,help='for --cycle, also show the idle range and bordering FU issues')
    parser.add_argument('--viewer-overlay',action='store_true',help='append derived idle lanes to a separate pipeline CSV')
    args = parser.parse_args()
    if args.viewer_overlay:
        if not args.output:
            parser.error('provide the audit directory and a new pipeline CSV path')
        viewer_overlay(args.folder,args.output)
    elif args.cycle is not None:
        point=(explain_gap(args.folder,args.cycle,args.audit_dir) if args.audit_dir is not None
               else explain(args.folder,args.cycle))
        print(json.dumps(point,indent=2))
    elif args.matrix:
        write_matrix(args.folder)
    elif args.output:
        audit(args.folder,args.output)
    else:
        parser.error('provide an output directory for a trace audit, or --matrix')
