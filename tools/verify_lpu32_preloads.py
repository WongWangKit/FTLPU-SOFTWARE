"""Audit LPU32 W8A16 decoder preloads, striping and compute overlap.

Input is the JSON from compare_lpu32_dma.py. Count elapsed intervals once,
and disaggregate the emitted DMA/RX/MEM commands by logical binding.
"""
import argparse
import bisect
import collections
import csv
import json
from pathlib import Path
import re

from analyze_runtime_pipeline import duration, intersect, merge, read_csv, windows
from compare_lpu32_dma import check, sha


def bandwidth(size, cycles):
    return dict(bytes=size, cycles=cycles, GBps=size * 0.5 / cycles,
                peak_fraction=size / (102.4 * cycles))


WIRES = (24, 25, 26, 27, 28, 29, 18, 19)


def audit(item, paired, striped=False, pipelined=False):
    folder = Path(item['folder'])
    clock = item['cycles']
    check(clock['unclassified'] == 0 and clock['idle_page_wait'] == 0, str(folder))
    log = (folder / 'run.log').read_text(encoding='utf8')
    check('ddr_peak_bytes_per_second=51200000000 lpu_clock_hz=500000000' in log, 'target')
    # The four full-size decoder fixtures use NMX2 and the same saved Plan.
    image = folder / 'device.ftlpu'
    check(sha(image) == sha(folder / 'replay.ftlpu') and b'NMX2' in image.read_bytes(),
          f'{folder}: replay')
    records = []
    compute, invocations = [], []
    reads = []
    traffic = collections.Counter()
    for row in read_csv(folder / 'pipeline.csv'):
        res = row['resource']
        if res.startswith('MXM.') and res.endswith('.Compute'):
            compute.extend(windows(row))
        if res == 'Session.Invocation':
            invocations.extend(windows(row))
        if res not in ('C2C.W.DMA', 'C2C.E.DMA', 'C2C.W.RX', 'MEM.W.WriteSync', 'MEM.W.Read',
                       'C2C.W.Prefetch', 'C2C.E.Prefetch', 'ICU.ProgramLoad',
                       'C2C.StatePageIn', 'C2C.HostInput', 'C2C.StatePageOut'):
            continue
        fields = dict(w.split('=', 1) for w in row['detail'].split() if '=' in w)
        if res == 'MEM.W.Read':
            if fields['bank'] == '1' and 20 <= int(fields['slice']) < 48 and fields['stream'] in ('E0', 'E10'):
                reads.extend((a, b, int(fields['slice'])) for a, b in windows(row))
            continue
        for a, b in windows(row):
            if a >= clock['ready']:
                continue
            check(a >= clock['start'] and b <= clock['ready'], 'window crossing')
            if res.endswith('.DMA'):
                traffic['dma_load'] += int(fields['vectors']) * 32
            if 'bytes' in fields:
                traffic[res] += int(fields['bytes'])
            records.append((a, b, res, fields))

    batches = sorted(((a, b, f) for a, b, res, f in records if res.endswith('.Prefetch')),
                     key=lambda x: x[0])
    starts = [a for a, _, _ in batches]
    events = collections.defaultdict(list)
    for a, b, res, f in records:
        i = bisect.bisect_right(starts, a) - 1
        if i >= 0 and a < batches[i][1]:
            check(b <= batches[i][1], f'crossing at {a}')
            events[i].append((a, b, res, f))
    # Older serial runs may preload another independent page before the
    # first consumer. Track ownership until that particular slice is reused.
    consumers = collections.defaultdict(collections.Counter)
    owners = collections.defaultdict(list)
    for i, (a, b, _) in enumerate(batches):
        for _, _, res, g in events[i]:
            if res == 'C2C.W.RX':
                owners[int(g['target_slice'])].append((a, b, i))
    for lo, hi, sl in reads:
        live = owners[sl]
        j = bisect.bisect_right(live, (lo+1,)) - 1
        check(j >= 0 and lo >= live[j][1] and hi <= (live[j+1][0] if j+1 < len(live) else clock['ready']),
              f'weight read outside ready window at {lo}')
        consumers[live[j][2]][sl] += hi - lo
    work, pairs, singles = [], [], []
    concurrent = collections.Counter()
    descriptors = 0
    elapsed = size = overlap = 0
    issued_during_compute = startup = streamed = 0
    compute = merge(compute)
    invocations.sort()
    starts_inv = [a for a, _ in invocations]
    linked_launches = set()
    live_batches = 0
    previous = {}
    last_batch = None
    for i, (a, b, f) in enumerate(batches):
        check(not i or a >= batches[i - 1][1], 'double counted preload interval')
        linked = f['phase'] == 'block_lookahead'
        if linked:
            launch = bisect.bisect_right(starts_inv, a) - 1
            check(pipelined and launch >= 0 and b <= invocations[launch][1], 'lookahead outside launch')
            check(launch not in linked_launches and launch + 1 < len(invocations), 'duplicate or orphan producer')
            linked_launches.add(launch)
            check(last_batch == (f['bindings'], int(f['page']) - 1), 'non-adjacent producer')
            streamed += 1
        else:
            check(f['phase'] == 'pre_execution' and int(f['transport_ready']) == b-a, 'phase')
            startup += b - a
        last_batch = f['bindings'], int(f['page'])
        ids = f['bindings'].split('+')
        d = sorted((t, int(g['stream']), int(g['ddr4']), int(g['vectors']))
                   for t, _, res, g in events[i] if res.endswith('.DMA'))
        rx = [(int(g['stream']), int(g['target_slice']), int(g['bank']))
              for _, _, res, g in sorted(events[i], key=lambda e: e[0]) if res == 'C2C.W.RX']
        nbytes = int(f['bytes'])
        check(len(ids) in (1, 2) and nbytes == sum(x[-1] * 32 for x in d), 'payload mismatch')
        # This fixture pairs equal-shaped Gate and Up pages.
        tiles, extra = divmod(nbytes, len(ids) * 1024)
        width = min(4, tiles) if striped else 1
        check(not extra and width and len(d) == len(rx) == len(ids) * width, 'issue counts')
        check(len({s for _, s, _ in rx}) == len(rx), 'duplicate MEM queue')
        descriptors += len(d)
        if linked:
            check(f['fabric_streams'] == '24/25/26/27' and f['candidate_lanes'] == '4', 'unsafe SR')
            check({x[1] for x in d} == set(range(min(4, len(d)))), 'missing D port')
            # Compare the linked physical ICU RX program with live DMA descriptors.
            linked_image = folder / 'icu' / str(launch)
            rx_csv = (linked_image / 'c2c_rx_W.icu.csv').read_text(encoding='utf-8-sig')
            emitted = re.findall(r'lane=(\d+) fabric_stream=W(\d+) vectors=(\d+)', rx_csv)
            check([tuple(map(int, spec)) for spec in emitted] ==
                  [(lane, WIRES[lane], rows) for _, lane, _, rows in d], 'linked RX differs from runtime DMA')
            check((linked_image / 'c2c_dma_W.icu.csv.imem.bin').stat().st_size > 0, 'missing DMA program')
        elif paired:
            check(f['fabric_streams'] == '/'.join(map(str, WIRES[:len(d)])) and
                  f['bandwidth'] == f'{len(d)*32}B/cycle' and f['candidate_lanes'] == '8',
                  f'wrong active lanes at {a}')
        writes = []
        expected_reads = collections.Counter()
        # RX and DMA are ordered queues. Sort matched pairs by DDR address
        # to restore logical binding order after interleaved dual prefetch.
        matched = sorted(zip(d, rx), key=lambda e: e[0][2])
        d, rx = zip(*matched)
        for k, (t, lane, addr, count) in enumerate(d):
            port, sl, bank = rx[k]
            check(lane == port and bank == int(f['bank']), 'D/RX route')
            if not linked:
                check(lane == k and t == a + k, 'standalone D order')
            group, part = divmod(k, width)
            check(count == (tiles // width + (part < tiles % width)) * 32, 'split through tile')
            if not part:
                check(not striped or (sl - 20) % 4 == 0, 'unaligned slice group')
                base = 20 + (sl - 20) // 4 if striped else sl
                key = ids[group]
                if linked:
                    check(base != previous[key], 'ping/pong group reused without rotation')
                previous[key] = base
                work.append((key, f['page'], base, bank, addr, tiles * 32))
            else:
                check(sl == rx[k-1][1]+1 and addr == d[k-1][2]+32*d[k-1][3], 'noncontiguous stripe')
            intervals = [(lo, hi) for lo, hi, res, g in events[i] if res == 'MEM.W.WriteSync'
                         and (int(g['slice']), int(g['bank']), g['stream']) == (sl, bank, f'W{WIRES[lane]}')]
            issued = merge(intervals)
            check(duration(issued) == count, f'write count at {a} lane {k}')
            writes.append(issued)
            expected_reads[sl] += count
        check(consumers[i] == expected_reads, f'{folder} batch {i}: {consumers[i]} vs {expected_reads}')
        if linked:
            live = intersect(merge(sum(writes, [])), compute)
            issued_during_compute += duration(live)
            live_batches += bool(live)
        if len(writes) > 1:
            edges = collections.Counter()
            for lane_writes in writes:
                for lo, hi in lane_writes:
                    edges[lo] += 1
                    edges[hi] -= 1
            last, active, shared = a, 0, 0
            for tick in sorted(edges):
                if active >= 2:
                    shared += tick - last
                    concurrent[active] += tick - last
                active += edges[tick]
                last = tick
            check(shared > 0, 'no simultaneous writes')
            overlap += shared
        if len(ids) == 2:
            check(paired and (linked or [x[2] for x in work[-2:]] == [24, 25]), 'unexpected pair')
            check(intersect(merge(sum(writes[:width], [])), merge(sum(writes[width:], []))),
                  'no cross-page concurrent writes')
        if len(ids) == 2 or (not linked and work[-1][2] in (24, 25)):
            check(len(ids) == (2 if paired else 1), 'missed pair')
            pairs.append((nbytes, b-a))
        else:
            singles.append((nbytes, b-a))
        size += nbytes
        elapsed += b-a
    check(int(re.search(r'\bweight_page_prefetches=(\d+)', log)[1]) == len(work) and
          int(re.search(r'\bweight_page_prefetch_bytes=(\d+)', log)[1]) == size and
          startup == clock['weights_outside'], 'runtime accounting')
    check(traffic['dma_load'] == size + traffic['C2C.HostInput'] + traffic['C2C.StatePageIn'],
          'unaccounted DMA bytes')
    payload = traffic['dma_load'] + traffic['C2C.StatePageOut'] + traffic['ICU.ProgramLoad']
    standalone = list((folder / 'result.pre_execution').glob('*.ftlpu'))
    check(standalone and all(p.stat().st_size for p in standalone), 'missing standalone ICU')
    return work, dict(pages=len(work), batches=len(batches), standalone_icu=len(standalone),
                      descriptors=descriptors, concurrent_writers=concurrent,
                      lookahead_batches=streamed, compute_write_cycles=issued_during_compute,
                      outside=startup, inside=elapsed-startup, live_batches=live_batches,
                      single=bandwidth(sum(n for n, _ in singles), sum(t for _, t in singles)),
                      gate_up=bandwidth(sum(n for n, _ in pairs), sum(t for _, t in pairs)),
                      weight=bandwidth(size, elapsed), simultaneous_mem_cycles=overlap,
                      traffic=traffic, layer=bandwidth(payload, clock['total']), device=sha(image))


def control_traffic(item):
    """Control fixtures have no weight pages. Measure actual padded transfers."""
    folder = Path(item['folder'])
    trace = folder / 'pipeline.csv'
    if not trace.exists():
        trace = folder / 'runtime.pipeline.csv'
    clock = item['cycles']
    check(clock['weights_outside'] == 0, 'unexpected weight paging in control')
    traffic = collections.Counter()
    for row in read_csv(trace):
        res = row['resource']
        if res not in ('C2C.W.DMA', 'C2C.E.DMA', 'ICU.ProgramLoad', 'C2C.StatePageOut'):
            continue
        fields = dict(w.split('=', 1) for w in row['detail'].split() if '=' in w)
        for a, b in windows(row):
            if a >= clock['ready']:
                continue
            check(clock['start'] <= a and b <= clock['ready'], 'partial DMA window')
            if res.endswith('.DMA'):
                traffic['dma_load'] += int(fields['vectors']) * 32
            else:
                traffic[res] += int(fields['bytes'])
    # Physical MEM reads of retained recurrent states, once per queue
    # in each drained store batch. Each iMEM PC repeats the same counter.
    if folder.name == 'producer':
        with (folder / 'actual.ddr_store_icu.tsv').open(encoding='utf-8-sig') as src:
            for r in csv.DictReader(src, delimiter='\t'):
                if r['queue'] == 'MEM' and r['pc'] == '0':
                    check(int(r['sync_completed']) > 0 and int(r['batch_end']) <= clock['ready'],
                          'uncommitted DDR store')
                    traffic['retained_state'] += int(r['queue_issued']) * 32
        check(traffic['retained_state'] > 0, 'missing state handoff')
    check(traffic['dma_load'] and traffic['ICU.ProgramLoad'], 'missing control traffic')
    return dict(traffic=traffic, layer=bandwidth(sum(traffic.values()), clock['total']))


def verify(name, row, striped=False, pipelined=False):
    old, new = row['before'], row['after']
    weighted = name.startswith(('q25/', 'q3full/'))
    same = ('inputs', 'outputs', 'logical_macs')
    if not ((striped or pipelined) and weighted):
        same += ('image', 'icu')
    for key in same:
        check(old[key] == new[key], f'{name}: changed {key}')
    for key in ('mxm_slot_cycles', 'vxm_slot_cycles'):
        check(old['net'][key] == new['net'][key], f'{name}: changed {key}')
    for output in old['outputs']:
        check((Path(old['folder']) / output).read_bytes() == (Path(new['folder']) / output).read_bytes(),
              f'{name}: byte mismatch in {output}')
    if not weighted:
        left, right = control_traffic(old), control_traffic(new)
        check(left['traffic'] == right['traffic'], f'{name}: control traffic changed')
        return dict(before=left, after=right)
    if pipelined:
        a, left = audit(old, True, True)
        b, right = audit(new, True, True, True)
        def payload(work):
            by_binding = collections.Counter()
            for binding, _, _, bank, _, rows in work:
                by_binding[binding, bank] += rows
            return by_binding
        check(payload(a) == payload(b), f'{name}: changed logical weight payload')
        for key in ('dma_load', 'C2C.StatePageOut', 'C2C.HostInput', 'C2C.StatePageIn'):
            check(left['traffic'][key] == right['traffic'][key], f'{name}: changed {key}')
        check(right['lookahead_batches'] and right['compute_write_cycles'] and
              right['outside'] < left['outside'], f'{name}: no observed overlap')
        check(left['standalone_icu'] - right['standalone_icu'] ==
              left['batches'] - right['batches'] + right['lookahead_batches'], 'standalone count')
        print(name, right['lookahead_batches'], 'lookahead batches, concurrent MXM/MEM cycles',
              right['compute_write_cycles'])
        return dict(before=left, after=right)
    a, left = audit(old, striped)
    b, right = audit(new, True, striped)
    check(a == b, f'{name}: logical pages, DDR address or payload changed')
    if striped:
        for key in ('dma_load', 'C2C.StatePageOut', 'C2C.HostInput', 'C2C.StatePageIn'):
            check(left['traffic'][key] == right['traffic'][key], f'{name}: changed {key}')
        check(left['batches'] == right['batches'] and left['standalone_icu'] == right['standalone_icu']
              and right['single']['cycles'] < left['single']['cycles'], f'{name}: single-page delivery')
    else:
        check(left['traffic'] == right['traffic'] and left['device'] == right['device'],
              f'{name}: payload or image changed')
        check(left['batches'] - right['batches'] == left['standalone_icu'] - right['standalone_icu'] > 0,
              f'{name}: unexpected standalone ICU count')
    check(right['gate_up']['cycles'] < left['gate_up']['cycles'], f'{name}: no improvement')
    print(name, left['gate_up'], '->', right['gate_up'], 'MEM overlap', right['simultaneous_mem_cycles'])
    return dict(before=left, after=right)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument('--striped', action='store_true', help='compare paired baseline with multi-slice pages')
    strategy.add_argument('--overlap', action='store_true', help='compare striped and double buffered execution')
    args = parser.parse_args()
    report = {k: verify(k, v, args.striped, args.overlap) for k, v in json.loads(args.comparison.read_bytes()).items()}
    check(report, 'empty run set')
    args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
