"""Audit existing compiler transports against actual runtime FU issues (no lowering)."""
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


def overlap_cycles(row, begin, end):
    """Intersect a repeated runtime FU span without expanding the whole trace."""
    start, stop = int(row['start']), int(row['end'])
    inner, outer = int(row['inner_count']), int(row['outer_count'])
    di, do = int(row['inner_interval']), int(row['outer_interval'])
    skip = int(row['skip_first'])
    total = 0
    for o in range(outer):
        first = start+o*do
        last = stop+o*do
        if di:
            low = max(0, (begin-last)//di+1)
            high = min(inner, (end-1-first)//di+1)
        else:
            low, high = 0, inner if first < end and begin < last else 0
        for i in range(low, high):
            if o*inner+i < skip:
                continue
            total += max(0, min(end, last+i*di)-max(begin, first+i*di))
    return total


def audit(directory):
    summary = json.loads((directory/'summary.json').read_text())
    assert summary['status'] == 'passed', summary['status']
    plan = json.loads((directory/'graph_plan.json').read_text())
    queues, waits = defaultdict(list), []
    sxm_tiles = 0
    with (directory/'runtime.pipeline.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['resource'] == 'ICU.PageReadyWait':
                # Identical wait lengths may be coalesced into repeat/repeat2d
                # rows by the runtime writer. Every occurrence shifts the
                # subsequent physical timeline, just like a single wait.
                inner, outer = int(row['inner_count']), int(row['outer_count'])
                for o in range(outer):
                    for i in range(inner):
                        if o*inner+i < int(row['skip_first']):
                            continue
                        delta = o*int(row['outer_interval'])+i*int(row['inner_interval'])
                        waits.append((int(row['start'])+delta, int(row['end'])+delta))
            if row['resource'] in ('SXM.E.Transpose', 'SXM.W.Transpose'):
                sxm_tiles += int(row['inner_count'])*int(row['outer_count'])-int(row['skip_first'])
            resource = re.fullmatch(r'MEM\.([EW])\.(Read|Write|WriteTap)', row['resource'])
            address = re.search(r'slice=(\d+) bank=(\d+)', row['detail'])
            if resource and address:
                queues[(resource[1], resource[2], int(address[1]), int(address[2]))].append(row)
    waits.sort()
    assert sum(b-a for a,b in waits) == summary['timing']['weight_page_wait_cycles']
    def runtime(cycle):
        cycle += summary['timing']['initial_ingress_cycles']
        for begin, end in waits:
            if cycle >= begin:
                cycle += end-begin
        return cycle
    totals, phases, domains = defaultdict(int), {}, []
    for item in plan['linker_mem_transports']:
        assert item['route'] in ('passive_sr', 'passive_sr_multicast'), item
        item = dict(item)
        begin, end = runtime(item['start']), runtime(item['end'])
        vectors, planes = item['vectors'], item['byte_planes']
        def count(side, op, first_slice, bank):
            return sum(overlap_cycles(row, begin, end) for byte in range(planes)
                       for row in queues[(side[0].upper(), op, first_slice+byte, bank)])
        reads = count(item['source_side'], 'Read', item['source_slice'], item['source_bank'])
        writes = count(item['destination_side'], 'Write', item['destination_slice'], item['destination_bank'])
        assert reads == writes == vectors*planes, (item, reads, writes)
        tap = bool(item.get('local_tap'))
        if tap:
            tapped = count(item['source_side'], 'WriteTap', item['destination_slice'], item['destination_bank'])
            assert tapped == vectors*planes, (item, tapped)
        read_bytes, write_bytes = reads*32, writes*32*(1+tap)
        item.update(runtime_start=begin, runtime_end=end, runtime_coverage_passed=True,
                    payload_read_bytes=read_bytes, payload_write_bytes=write_bytes)
        domains.append(item)
        phase = phases.setdefault(item['phase'], dict(domains=0, read_bytes=0, write_bytes=0))
        phase['domains'] += 1
        phase['read_bytes'] += read_bytes
        phase['write_bytes'] += write_bytes
        totals['pure_copy_domains'] += 1
        totals['payload_read_bytes'] += read_bytes
        totals['payload_write_bytes'] += write_bytes
    return dict(status='passed', scope=summary['scope'], sequence=summary['sequence'],
                precision=summary['precision'], diagnostic_only=True,
                cycle_mapping=dict(initial_ingress=summary['timing']['initial_ingress_cycles'],
                                   page_ready_waits=[dict(start=a, end=b) for a, b in waits]),
                aggregate=dict(totals), phases=phases, domains=domains,
                runtime_sxm_transpose_tiles=sxm_tiles,
                native_query_access=[p for n in plan['nodes'] for p in n.get('access_plans', [])
                                     if p.get('strategy') == 'flash_native_query_addresses'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--baseline', type=Path, required=True)
    args = parser.parse_args()
    directory, baseline = args.directory.resolve(), args.baseline.resolve()
    after, before = audit(directory), audit(baseline)
    current = json.loads((directory/'summary.json').read_text())
    previous = json.loads((baseline/'summary.json').read_text())
    assert current['signatures']['target'] == previous['signatures']['target']
    assert current['signatures']['kernel'] == previous['signatures']['kernel']
    for field in ('precision', 'input_sha256', 'weight_sha256', 'gamma_sha256', 'limits'):
        assert current[field] == previous[field], field
    comparisons = []
    for index, name in enumerate(current['outputs']):
        old, new = (baseline/f'actual.{index}.bin').read_bytes(), (directory/f'actual.{index}.bin').read_bytes()
        assert old == new, f'output {index} ({name}) changed'
        comparisons.append(dict(index=index, name=name, bit_identical=True,
                                sha256=hashlib.sha256(new).hexdigest()))
    comparison = dict(status='passed', same_model_input_weights_precision_target=True,
                      outputs=comparisons, before=before['aggregate'], after=after['aggregate'],
                      timing_before=previous['timing'], timing_after=current['timing'],
                      sxm_transpose_tiles_before=before['runtime_sxm_transpose_tiles'],
                      sxm_transpose_tiles_after=after['runtime_sxm_transpose_tiles'],
                      program_bytes_before=(baseline/'actual.runtime.ftlpu').stat().st_size,
                      program_bytes_after=(directory/'actual.runtime.ftlpu').stat().st_size,
                      runtime_pipeline=str(directory/'runtime.pipeline.csv'),
                      runtime_icu_programs=current['runtime_icu_index'])
    (directory/'mem_to_mem_audit.json').write_text(json.dumps(after, indent=2)+'\n')
    (directory/'mem_transport_comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
    print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    main()
