"""Attribute L20 B1 decode cycles using executed ICU PCs and C2C trace events."""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from lpu32_trace_utilization import measure_model_compute


def interval(start, end):
    if start > end:
        raise ValueError(f'Reversed cycle interval {start}, {end}')
    return dict(start=start, end_exclusive=end, cycles=end-start)


def repeats(row):
    return int(row['inner_count'])*int(row['outer_count']) - int(row['skip_first'])


def spans(row):
    start, end = int(row['start']), int(row['end'])
    inner, step = int(row['inner_count']), int(row['inner_interval'])
    for j in range(int(row['outer_count'])):
        base = j*int(row['outer_interval'])
        first = int(j == 0 and bool(int(row['skip_first'])))
        if first >= inner:
            continue
        if step <= end-start:
            yield start+base+first*step, end+base+(inner-1)*step
        else:
            for i in range(first, inner):
                yield start+base+i*step, end+base+i*step


def coverage(spots):
    ordered = sorted(spots)
    if not ordered:
        return None
    left, right = ordered[0]
    busy = 0
    for a,b in ordered[1:]:
        if a > right:
            busy += right-left
            left = a
        right = max(right,b)
    return dict(**interval(ordered[0][0],right), occupied_cycles=busy+right-left)


def selection_mode(global_rows, position, tokens, ratio, keep):
    visible = min(global_rows, (position+tokens)//ratio)
    return 'dynamic' if visible > keep else 'static'


def marker_commands(folder, node, writes):
    """The linked exporter reports VXM word PCs and raw MEM macro command ordinals."""
    start, end = node['nominal_start'], node['nominal_end']
    commands = {}
    files = [(f'vxm_alu{i}.icu.csv', f'VXM.C{i}', None, None) for i in range(8)]
    if writes:
        layout, = node['direct_output_layouts']
        sides = ('E','W') if layout['hemisphere']=='both' else (layout['hemisphere'],)
        bank = layout['bank']
        for side in sides:
            for sl in layout['slices']:
                files.append((f'mem_{side}_slice{sl:02d}_bank{bank}.icu.csv', f'MEM.{side}.Write', sl, bank))
    for filename, resource, sl, bank in files:
        with (folder/filename).open(newline='') as stream:
            for row in csv.DictReader(line for line in stream if not line.startswith('#')):
                if (row['phase']!='execution' or row['opcode'] not in ('CONFIG','MEM_WRITE_MACRO')
                        or not start <= int(row['start_cycle']) < end):
                    continue
                if int(row['end_cycle']) >= end:
                    raise ValueError(f'{filename} command crosses marker node {node["name"]}')
                pc = int(row['pc_word']) if row['pc_word'] else int(re.search(r'command_ordinal=(\d+)',row['details'])[1])
                commands[resource,sl,bank,pc] = filename
    if not commands or writes and not any(key[1] is not None for key in commands):
        raise ValueError(f'No executed ICU marker for {node["name"]}')
    return commands


def characterize_execution(out):
    out = Path(out)
    t, d, w, c, position, window, ratio, keep = map(int,(out/'requests.txt').read_text().split())
    header = (out/'kv_ingress.plan').read_text().splitlines()[0].split()
    mode = selection_mode(c,position,t,ratio,keep)
    if header[:2] != ['causal_kv_v2',mode] or t != 1:
        raise ValueError('Expected a single-query trace and matching linked ingress mode')
    cache_base,index_base = map(int,header[2:])
    global_base = cache_base+w*d*2
    half_bytes = c*d
    with (out/'runtime.pipeline.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    by_resource = defaultdict(list)
    for row in rows:
        by_resource[row['resource']].append(row)
    calls = by_resource['Session.Invocation']
    index_calls = [r for r in calls if ' name=indices ' in r['detail']]
    core, = [r for r in calls if ' name=query0 ' in r['detail']]
    attention = interval(int(core['start']),int(core['end']))
    macs_per_query = re.search(r'%q:tensor<1x1x(\d+)x(\d+)xbf16>',(out/f'core{min(window,position+1)+min(c,keep,(position+1)//ratio)}'/'kernel.mlir').read_text())
    heads, width = map(int,macs_per_query.groups())
    assert width == d
    products = heads*d*(min(window,position+1)+min(c,keep,(position+1)//ratio))
    logical_macs = dict(attention_QK=products, attention_PV=products)
    report = dict(selection_mode=mode, position=position, visible_global_rows=min(c,(position+1)//ratio),
                  topk=keep, attention_core=attention, intervals='Runtime cycles, half-open. Nested event spans are not additive.')
    if mode == 'static':
        if index_calls or by_resource['C2C.IndexedKVRead']:
            raise ValueError('This trace includes a separate selection or indirect read on the short-table control')
    else:
        scoring, = index_calls
        begin, end = int(scoring['start']), int(scoring['end'])
        slots = out/'runtime_icu_programs/invocation0'
        nodes = json.loads((out/'topk/graph_plan.json').read_bytes())['nodes']
        score, = [n for n in nodes if n['name']=='scores.score_bf16']
        first_select, = [n for n in nodes if n['name']=='index_bytes.fp32']
        score_pcs = marker_commands(slots,score,True)
        select_pcs = marker_commands(slots,first_select,False)
        evidence = defaultdict(list)
        for row in rows:
            if not begin <= int(row['start']) < end:
                continue
            resource = row['resource']
            if not (resource.startswith('VXM.') or resource.startswith('MEM.') and resource.endswith('.Write')):
                continue
            fields = dict(re.findall(r'\b(pc|slice|bank)=(\d+)',row['detail']))
            key = (resource,int(fields['slice']) if 'slice' in fields else None,
                   int(fields['bank']) if 'bank' in fields else None,int(fields['pc']))
            if key in score_pcs or key in select_pcs:
                evidence[key].extend(spans(row))
        if evidence.keys() != score_pcs.keys() | select_pcs.keys():
            raise ValueError('Runtime did not issue every identified producer and consumer marker')
        writes = coverage(p for k in score_pcs if k[1] is not None for p in evidence[k])
        consumer = coverage(p for k in select_pcs for p in evidence[k])
        gap = interval(writes['end_exclusive'],consumer['start'])
        gap_activity = defaultdict(list)
        for row in rows:
            r = row['resource']
            if not (r.startswith(('MEM.','SXM.')) or r.endswith('.Compute') or r.startswith('VXM.')
                    and row['detail'].split()[0]!='bypass'):
                continue
            for a,b in spans(row):
                a,b = max(a,gap['start']),min(b,gap['end_exclusive'])
                if b>a:
                    gap_activity[r.split('.')[0]].append((a,b))
        report.update(joint_invocation=interval(begin,end),scoring_through_last_bf16_write=interval(begin,writes['end_exclusive']),
                      score_output_writes=writes, layout_handoff=gap,
                      handoff_active_cycles={k:coverage(v)['occupied_cycles'] for k,v in gap_activity.items()},
                      topk_from_first_fp32_vxm=interval(consumer['start'],end), first_selection_vxm=consumer,
                      executed_pc_markers=[dict(queue=file,pc=key[3],node=node['name'],timing=coverage(evidence[key]))
                          for node,commands in ((score,score_pcs),(first_select,select_pcs)) for key,file in commands.items()])
        store_rows = by_resource['C2C.DeviceStore']
        store = coverage(span for row in store_rows for span in spans(row))
        tables = by_resource['C2C.TableLookup']
        gather = coverage(span for row in tables for span in spans(row))
        transfer = defaultdict(list)
        byte_counts = defaultdict(int)
        index_writes = []
        for r in rows:
            resource = r['resource']
            if not (resource.endswith('.DMA') or resource in ('C2C.IndexedKVRead','C2C.IndexResolved')):
                continue
            at = int(r['start'])
            f = dict(re.findall(r'\b(ddr4|index_ddr|address|vectors)=(\d+)',r['detail']))
            if store['start'] <= at < store['end_exclusive'] and resource.endswith('.DMA'):
                address = int(f['ddr4'])
                if repeats(r) != 1:
                    raise ValueError('Index-store descriptor with repeated addressing requires decoding its stride')
                index_writes.append((address,address+32*int(f['vectors'])))
                label = 'index_table_store_dma_issue'
            elif gather['start'] <= at < gather['end_exclusive']:
                if resource.endswith('.DMA'):
                    address = int(f['ddr4'])
                    if 'index_ddr' in f:
                        label = 'global_indirect_dma_issue'
                    elif cache_base <= address < global_base:
                        label = 'window_direct_dma_issue'
                    else:
                        raise ValueError('Unexpected KV DMA source address')
                else:
                    plane,offset = divmod(int(f['address'])-global_base,half_bytes)
                    if plane not in (0,1) or offset%32 or int(f['index_ddr'])<index_base:
                        raise ValueError('Invalid indexed half-table read')
                    label = ('resolved' if resource=='C2C.IndexResolved' else 'read_request')+f'_half{plane}'
            else:
                continue
            transfer[label].extend(spans(r))
            if resource.endswith('.DMA') or resource=='C2C.IndexedKVRead':
                byte_counts[label] += repeats(r)*int(f.get('vectors',1))*32
        expected = keep*d
        assert byte_counts['read_request_half0']==byte_counts['read_request_half1']==expected
        assert byte_counts['global_indirect_dma_issue']==2*expected
        assert byte_counts['window_direct_dma_issue']==min(window,position+1)*d*2
        index_writes.sort()
        store_bytes = byte_counts['index_table_store_dma_issue']
        if (index_writes[0][0] != index_base or index_writes[-1][1] != index_base+store_bytes
                or any(first[1] != second[0] for first,second in zip(index_writes,index_writes[1:]))
                or index_base < global_base+2*half_bytes):
            raise ValueError('Index write footprint overlaps KV or differs from the linked index table')
        report.update(index_ddr_base=index_base,index_store=store, kv_gather=gather,
                      kv_gather_attention_overlap_cycles=max(0,min(gather['end_exclusive'],attention['end_exclusive'])-max(gather['start'],attention['start'])),
                      window_ddr_base=cache_base,global_half_ddr_bases=[global_base,global_base+half_bytes],
                      ddr_byte_intervals=dict(window=[cache_base,global_base],
                          global_half0=[global_base,global_base+half_bytes],
                          global_half1=[global_base+half_bytes,global_base+2*half_bytes],
                          index_store=[index_base,index_base+store_bytes]),
                      dma_events={label:dict(**coverage(s),bytes=byte_counts[label]) if label in byte_counts else coverage(s)
                                  for label,s in transfer.items()})
        head_shape = re.search(r'%index_q:tensor<1x(\d+)x(\d+)xbf16>',(out/'topk/kernel.mlir').read_text())
        hidx,didx = map(int,head_shape.groups())
        logical_macs['indexer_QK'] = c*hidx*didx
    usage = measure_model_compute(out,attention['end_exclusive'],1,1024,logical_macs)
    (out/'fu_utilization.json').write_text(json.dumps(usage, indent=2)+'\n')
    report['input_to_output_ready'] = usage['input_to_output_ready']
    report['compute_window'] = usage['compute_window']
    return report
