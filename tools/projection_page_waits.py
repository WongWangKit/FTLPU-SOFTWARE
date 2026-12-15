"""Reconcile weight-page DMA, MEM reads and exposed waits in a B32 Q/KV run."""
import argparse
import bisect
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def occurrences(row):
    width = int(row['end']) - int(row['start'])
    for j in range(int(row['outer_count'])):
        base = int(row['start']) + j * int(row['outer_interval'])
        first = int(j == 0 and int(row['skip_first']) != 0)
        for i in range(first, int(row['inner_count'])):
            start = base + i * int(row['inner_interval'])
            yield start, start + width


def audit(folder):
    graph = json.loads((folder / 'graph_plan.json').read_text())
    nodes = {n['node']: n for n in graph['nodes']}
    events = {}
    for line in (folder / 'execution.log').read_text().splitlines():
        if 'FTLPU executable page complete:' in line:
            event = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', line)}
            events[event['binding'], event['page']] = event
    pages = []
    queues = defaultdict(list)
    ready = {}
    for placement in sorted(graph['weight_page_placements'], key=lambda p: p['consumer_node']):
        node = nodes[placement['consumer_node']]
        event = events[placement['binding'], 0]
        projection, = node['native_projections']
        index = len(pages)
        page = dict(node=node['name'], bank=event['bank'], columns=projection['n'],
                    nominal_start=node['nominal_start'], nominal_end=node['nominal_end'],
                    dma_start=event['actual_start'], transport_ready=event['transport_ready'],
                    dma_complete=event['actual_ready'], first_read=None, last_read_end=None,
                    read_word_cycles=0, icu_read_issues=0, expected_bytes=projection['n'] * projection['k'],
                    wait=0, wait_during_own_dma=0, wait_during_prior_dma=0,
                    wait_before_dma_other=0, reuse_gap=None)
        if page['transport_ready'] in ready:
            raise ValueError('Page wait would be ambiguous at a shared ready time')
        ready[page['transport_ready']] = index
        for sl in placement['slices']:
            queues[sl, page['bank']].append((page['transport_ready'], index))
        pages.append(page)
    waits = []
    with (folder / 'runtime.pipeline.csv').open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['resource'] == 'ICU.PageReadyWait':
                waits.extend(occurrences(row))
            if row['resource'] not in ('MEM.E.Read', 'MEM.W.Read'):
                continue
            match = re.search(r'slice=(\d+) bank=(\d+)', row['detail'])
            slots = queues.get(tuple(map(int, match.groups()))) if match else None
            if not slots:
                continue
            for start, end in occurrences(row):
                pos = bisect.bisect_right(slots, (start, len(pages))) - 1
                if pos < 0:
                    raise ValueError(f'MEM read before first ingress at {start}')
                page = pages[slots[pos][1]]
                page['first_read'] = min(start, page['first_read'] if page['first_read'] is not None else start)
                page['last_read_end'] = max(end, page['last_read_end'] or 0)
                page['read_word_cycles'] += end - start
    for (sl, bank), slots in queues.items():
        starts = [pages[i]['nominal_start'] for _, i in slots]
        for side in ('E', 'W'):
            path = folder / 'runtime_icu_programs' / f'mem_{side}_slice{sl}_bank{bank}.icu.csv'
            with path.open(newline='') as f:
                for inst in csv.DictReader(line for line in f if not line.startswith('#')):
                    if inst['opcode'] != 'MEM_READ_MACRO':
                        continue
                    pos = bisect.bisect_right(starts, int(inst['start_cycle'])) - 1
                    if pos < 0:
                        raise ValueError(f'Unexpected early weight read in {path}')
                    page = pages[slots[pos][1]]
                    if int(inst['end_cycle']) > page['nominal_end']:
                        raise ValueError(f'Weight macro exceeds its projection in {path}')
                    page['icu_read_issues'] += int(inst['expanded_fu_issues'])
    last_reads = {}
    placements = {nodes[p['consumer_node']]['name']: p for p in graph['weight_page_placements']}
    for page in pages:
        placement = placements[page['node']]
        prior = [last_reads[sl, page['bank']] for sl in placement['slices'] if (sl, page['bank']) in last_reads]
        if prior:
            page['reuse_gap'] = page['dma_start'] - max(prior)
        # This audit covers packed E4M3 weights on the 32-byte LPU32 port.
        if (page['icu_read_issues'] != page['read_word_cycles']
                or page['read_word_cycles'] * 32 != page['expected_bytes'] or (prior and page['reuse_gap'] < 0)):
            raise ValueError(f'Weight read volume or slot lifetime mismatch: {page}')
        for sl in placement['slices']:
            last_reads[sl, page['bank']] = page['last_read_end']
    for start, end in waits:
        if end not in ready:
            raise ValueError(f'No matching page transport completion for wait [{start}, {end})')
        i = ready[end]
        page = pages[i]
        own = end - max(start, page['dma_start'])
        prior = sum(max(0, min(end, p['dma_complete'], page['dma_start']) - max(start, p['dma_start']))
                    for p in pages[:i])
        page['wait'] += end - start
        page['wait_during_own_dma'] += own
        page['wait_during_prior_dma'] += prior
        page['wait_before_dma_other'] += end - start - own - prior
    with (folder / 'projection_page_waits.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(pages[0]))
        writer.writeheader()
        writer.writerows(pages)
    return pages


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    for folder in parser.parse_args().folders:
        pages = audit(folder)
        print(folder.name, len(pages), 'pages;', sum(p['wait'] for p in pages), 'page wait cycles')
