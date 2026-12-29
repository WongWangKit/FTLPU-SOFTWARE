"""Audit paired LPU32 runs from compare_lpu32_dma.py using linked ICU exports.

Compare NMX2 issue sequences independently of the compiler, including backend
address induction. Count the 12-word header once per image and DDR padding
once per DMA transfer. No host-side model computation or instruction rewriting.
"""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import struct

from compare_lpu32_dma import check
from verify_lpu32_preloads import audit, control_traffic


STREAMS = ('Compute', 'Load', 'Parameter', 'Dequant', 'Backend')


def decode(path, stats):
    buf = path.read_bytes()
    w = struct.unpack(f'<{len(buf)//4}I', buf)
    check(len(w) >= 12 and w[0] == 0x32584D4E and 1 <= w[1] <= 32 and w[2] <= 1,
          f'invalid NMX2 header {path}')
    pc = 12
    streams = [[] for _ in STREAMS]
    for _ in range(w[11]):
        h, start = w[pc:pc+2]
        size = 2 + (h >> 5 & 7).bit_count()
        fields = iter(w[pc+2:pc+size])
        count = next(fields) if h & 32 else 1
        interval = next(fields) if h & 64 else 1
        step = next(fields) if h & 128 else 0
        if step >= (1 << 31):
            step -= 1 << 32
        stream, op = h & 7, (h & 0x7fffffff) >> 8
        outer, period, stride, toggle = 1, 0, 0, False
        if h >> 31:
            ext, period = w[pc+size:pc+size+2]
            size += 2
            outer, toggle = ext & 0x3fffffff, bool(ext >> 31)
            if ext & 0x40000000:
                stride, = struct.unpack_from('<i', buf, 4*(pc+size))
                size += 1
                check(stride and stream == 4, f'invalid outer address step {path}')
            check(outer >= 2 and (not toggle or stream in (0, 1)), f'invalid outer run {path}')
            stats['outer_runs'] += 1
            stats['toggle_runs'] += int(toggle)
            stats['backend_outer_runs'] += int(stream == 4)
        count *= w[1] if h & 8 else 1
        check(stream < len(STREAMS) and 0 < count*outer <= 1048576 and interval and start and
              (outer == 1 or (count-1)*interval < period) and
              start+(outer-1)*period+(count-1)*interval < 2**32 and (stream == 4 or not step), str(path))
        if h & 16:
            check(stream in (0, 1), str(path))
            op = (op & ~(1 << stream)) | (w[2] << stream)
        for tile in range(outer):
            word = (op ^ ((tile & 1) << stream) if toggle else op) + 4*tile*stride
            streams[stream].append((start+period*tile, count, interval, word, step))
        name = STREAMS[stream]
        stats[name+'_runs'] += 1
        stats[name+'_words'] += size
        stats[name+'_issues'] += count*outer
        stats['issues'] += count*outer
        pc += size
    check(pc == len(w), f'bad NMX2 size {path}')
    stats.update(images=1, words=pc, runs=w[11], dma_bytes=(len(buf)+31)//32*32)
    return w[:11], streams


def issues(runs):
    last = 0
    for start, count, interval, word, step in sorted(runs):
        check(start > last, 'overlapping NMX2 stream runs')
        for i in range(count):
            last = start + i * interval
            # Backend has two low opcode bits followed by the accumulator address.
            yield last, word + 4*i*step


def images(item):
    folder = Path(item['folder'])
    if (folder/'runtime_icu_programs').is_dir():
        roots = [folder/'runtime_icu_programs']
    else:
        dirs = [folder] if (folder/'icu').is_dir() else [folder/'prefill', *sorted(folder.glob('decode*'))]
        roots = [d for f in dirs for d in (f/'icu').iterdir() if d.is_dir() and d.name.isdigit()]
    check(len(roots) == item['cycles']['invocations'], f'missing ICU blocks in {folder}')
    result = {}
    for root in roots:
        with (root/'native_images.csv').open(newline='') as f:
            records = list(csv.DictReader(f))
        for r in records:
            if r['format'] != 'NMX2':
                continue
            path = root/r['file']
            check(path.name == f"NMX2_{r['unit']}.bin" and
                  path.stat().st_size == int(r['bytes']) == 4*int(r['words']), str(path))
            result[str(path.relative_to(folder))] = path
    return result


def verify(name, pair, *, other_dma_saving=0):
    old, new = pair['before'], pair['after']
    for field in ('inputs', 'outputs', 'logical_macs'):
        check(old[field] == new[field], f'{name}: changed {field}')
    for field in ('invocations', 'unclassified'):
        check(old['cycles'][field] == new['cycles'][field], f'{name}: changed {field}')
    for field in ('mxm_slot_cycles', 'vxm_slot_cycles'):
        check(old['net'][field] == new['net'][field], f'{name}: changed {field}')
    before, after = images(old), images(new)
    check(before.keys() == after.keys() and bool(before) == bool(new['logical_macs']),
          f'{name}: missing or extra MXM image')
    counts = [Counter(), Counter()]
    for key in before:
        h1, left = decode(before[key], counts[0])
        h2, right = decode(after[key], counts[1])
        check(h1 == h2, f'{key}: changed NMX2 ports or task')
        for stream, x, y in zip(STREAMS, left, right):
            check(list(issues(x)) == list(issues(y)), f'{name} {key}: {stream} issue mismatch')
        check(after[key].stat().st_size <= before[key].stat().st_size, f'{key}: larger NMX2')
    if name.startswith(('q25/', 'q3full/')):
        pages, l = audit(old, True, True, True)
        pages2, r = audit(new, True, True, True)
        check(pages == pages2, f'{name}: page bindings changed')
        check(l['lookahead_batches'] == r['lookahead_batches'] and r['compute_write_cycles'],
              f'{name}: missing compute overlap')
    else:
        l, r = control_traffic(old), control_traffic(new)
    traffic = Counter(l['traffic'])
    traffic.subtract(r['traffic'])
    check(traffic.pop('ICU.ProgramLoad', 0) == other_dma_saving + counts[0]['dma_bytes']-counts[1]['dma_bytes']
          and not any(traffic.values()), f'{name}: unexplained DDR traffic change')
    for side, stats in zip((l, r), counts):
        side['mxm'] = dict(stats)
    reduction = 1-counts[1]['words']/counts[0]['words'] if before else None
    print(name, 'NMX2 words', counts[0]['words'], '->', counts[1]['words'],
          'issues', counts[1]['issues'], 'cycles', old['cycles']['total'], '->',
          new['cycles']['total'], flush=True)
    return dict(before=l, after=r, word_reduction=reduction)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads(args.comparison.read_bytes())
    check(cases, 'empty comparison')
    results = {name: verify(name, pair) for name, pair in cases.items()}
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n', encoding='utf8')
