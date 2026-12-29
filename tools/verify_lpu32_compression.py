"""Compare the actual physical ICU images and loaded bytes of two LPU32 runs."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

from analyze_runtime_pipeline import windows
from compare_lpu32_dma import check
from verify_lpu32_mxm import verify
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'compiler/tests'))
from native_icu_export_check import expand_vxm_templates


class Bits:
    def __init__(self, data):
        self.bits = int.from_bytes(data, 'little')
        self.remaining = len(data)*8

    def take(self, n, signed=False):
        self.remaining -= n
        check(self.remaining >= 0, 'truncated MEM payload')
        v = self.bits & ((1 << n)-1)
        self.bits >>= n
        return v-(1 << n) if signed and v >> (n-1) else v


@lru_cache(maxsize=4096)
def mem(data):
    """Digest relative issue cycle, opcode, streams, flags and induced address."""
    b = Bits(data)
    get = b.take
    header = get(96)
    if header & 15 != 7 or header >> 28:
        return sha256(data).digest(), Counter(native_words=len(data)//12)
    count = header >> 4
    deltas = [(get(22), get(14, True)) for _ in range(get(3))]
    start, base = get(32), get(13)
    stats = Counter(descriptors=count)
    digest = sha256()
    last, seen = -1, 0
    while seen < count:
        n = get(16)+1 if get(1) else 1
        stats['templates'] += 1
        special = get(1)
        prefix = get(3) if special else None
        if special and prefix != 2:
            native = prefix | get(29) << 3
            inner, ii, step = get(32), get(32), get(32, True)
            outer, period, stride = get(32), get(32), get(32, True)
            check(get(2) == 1, 'expected MEM address induction')
            native &= ~(32767 << 15)
            stats['extended'] += 1
        else:
            shape, op = get(2), get(1)
            if special and get(1):
                op += 5
            native = op | get(6) << 3
            if special:
                native |= get(1) << 30
                stats['compact_special'] += 1
            native |= get(1) << 31
            inner, ii, step = (get(11)+1, get(8)+1, get(10, True)) if shape & 1 else (1,1,0)
            outer, period, stride = ((get(9)+1, get(15)+1+(inner-1)*ii, get(12, True))
                                     if shape & 2 else (1,1,0))
        check(0 < inner <= 65536 and 0 < outer <= 65536 and seen+n <= count, 'MEM shape')
        stats['diagonal'] += int(native & 7 in (5,6))
        stats['two_dimensional'] += n * int(inner > 1 and outer > 1)
        stats['issues'] += n*inner*outer
        for _ in range(n):
            if seen:
                symbol = (0 if not get(1) else 1 if not get(1) else 2+get(1)
                          if not get(1) else 4+get(1) if not get(1) else 6+get(1))
                if symbol == 7:
                    dt, da = (get(32), get(32, True)) if get(1) else (get(22), get(14, True))
                else:
                    dt, da = deltas[symbol]
                    stats['hits'] += 1
                start, base = start+dt, base+da
            seen += 1
            for j in range(outer):
                for i in range(inner):
                    t = start + j*period + i*ii
                    addr = base + j*stride + i*step
                    check(last < t and 0 <= addr < 8192, 'MEM time/address')
                    digest.update(struct.pack('<II', t, native | (addr << 15)))
                    last = t
    check(b.remaining < 96 and not b.bits, 'nonzero MEM padding')
    return digest.digest(), stats


def sxm(data):
    result, stats, t = [], Counter(), 0
    for h, operand, tail in struct.iter_unpack('<III', data):
        if h & 3 == 1:
            check(not (operand or tail), 'SXM NOP')
            stats['nops'] += 1
            t += h >> 2
        elif h >> 31:
            n, ii, m = 1+((h>>3)&255), 1+((h>>11)&255), 1+((h>>19)&4095)
            period, mod, step = tail & 65535, (tail>>16)&255, tail>>24
            check(n >= 2 and (m == 1 or period > (n-1)*ii), 'SXM time')
            check((not mod and not step) or (h & 4 and 0 < step < mod <= 32), 'SXM rotation')
            stats['loops'] += 1
            stats['outer'] += m > 1
            for j in range(m):
                for i in range(n):
                    shift = ((operand>>13)+i*step)%mod if mod else operand>>13
                    result.append((t+j*period+i*ii, h & 4, (operand & 8191) | shift << 13))
            t = result[-1][0]+1
        else:
            check(h in (0,4) and tail == 0, 'SXM opcode')
            result.append((t,h,operand))
            t += 1
    stats['issues'] = len(result)
    return (result,t), stats


def vxm(data):
    magic, rows, n = struct.unpack_from('<III',data)
    check(magic == 0x3158564e, 'expected NVX1')
    stats = Counter(commands=n & 0x7fffffff)
    if n >> 31:
        k, = struct.unpack_from('<I',data,12)
        stats['templates'] = k
        index = 16 + 96*k
        while index < len(data):
            tag, = struct.unpack_from('<I',data,index+4)
            index += 12 if tag >> 12 else 8
            stats['outer'] += bool(tag >> 12)
            stats['calls'] += 1
        data = expand_vxm_templates(data)
    check(len(data) == 12 + 100*stats['commands'], 'NVX1 image length')
    return data, stats


def roots(folder):
    if (folder/'runtime_icu_programs').exists():
        return [folder/'runtime_icu_programs']
    if (folder/'icu').exists():
        return sorted((p for p in (folder/'icu').iterdir() if p.name.isdigit()), key=lambda p:int(p.name))
    return [d for f in [folder/'prefill', *sorted(folder.glob('decode*'))] for d in roots(f)]


def images(root):
    entries = {}
    with (root/'index.csv').open() as f:
        for row in csv.DictReader(f):
            if row['active'] != '1':
                continue
            file = root/(row['file']+'.imem.bin')
            if root.name == 'runtime_icu_programs' and not file.exists():
                continue  # pre_execution is accounted in the data path
            key = {'mem':'MEM','sxm_transpose':'SXM','sxm_permute':'SXM'}.get(row['resource'],'C2C')
            entries[file.name] = key, file.read_bytes()
    with (root/'native_images.csv').open() as f:
        for row in csv.DictReader(f):
            entries[row['file']] = {'NVX1':'VXM','NMX2':'MXM'}[row['format']], (root/row['file']).read_bytes()
    return entries

def trace(folder, require_details):
    path = folder/('runtime.pipeline.csv' if (folder/'runtime_icu_programs').exists() else 'pipeline.csv')
    loads, detail, observed = [], Counter(), {}
    with path.open() as f:
        for row in csv.DictReader(line for i,line in enumerate(f)
                                  if i == 0 or '"ICU.ProgramLoad"' in line or '"ICU.ImageLoad"' in line):
            info = dict(x.split('=',1) for x in row['detail'].split() if '=' in x)
            for lo, hi in windows(row):
                if row['resource'] == 'ICU.ProgramLoad':
                    loads.append((lo,hi-lo,int(info['bytes'])))
                elif row['resource'] == 'ICU.ImageLoad':
                    data = {k:int(info[k]) for k in ('chain','request','first_data','source_done',
                            'first_write','last_write','commit','words','bytes')}
                    check(hi-lo == data['commit']-data['request'] and
                          data['request'] <= data['first_data'] <= data['first_write'] <=
                          data['last_write'] < data['commit'] and
                          data['first_data'] <= data['source_done'] <= data['commit'], 'image timing')
                    origin = lo-data['request']
                    group = observed.setdefault(origin, Counter())
                    group['commit'] = max(group['commit'],data['commit'])
                    group['bytes'] += data['bytes']
                    group['images'] += 1
                    unit = {'0':'MEM','4':'VXM','5':'SXM','6':'SXM','11':'MXM'}.get(info['kind'],'C2C')
                    detail[unit+'_words'] += data['words']
                    detail[unit+'_dma_bytes'] += data['bytes']
                    detail[unit+'_images'] += 1
                    detail[unit+'_first_data_latency_sum'] += data['first_data']-data['request']
                    detail[unit+'_write_gaps'] += data['last_write']-data['first_write']+1-data['words']
                    detail['chain'+info['chain']] += data['words']
                    detail['bytes'] += data['bytes']
                    detail['images'] += 1
    if require_details:
        check(detail['bytes'] == sum(x[2] for x in loads), 'missing per-image trace')
        for lo, duration, expected in loads:
            group = observed[lo]
            # Empty control directories (no DDR request) still retire after
            # their dependencies. Record that tail separately from bus traffic.
            check(0 < group['commit'] <= duration and group['bytes'] == expected, 'image timing/bytes mismatch')
            detail['post_data_commit_cycles'] += duration - group['commit']
    return sorted(loads), detail


def compare_images(name, pair):
    roots_by_side, loads, totals = [], [], []
    for field in ('before','after'):
        side = pair[field]
        folder = Path(side['folder'])
        roots_by_side.append(roots(folder))
        events, stats = trace(folder, field == 'after')
        check(len(events) == len(roots_by_side[-1]) == side['cycles']['invocations'], 'missing load')
        check(sum(x[1] for x in events) == side['cycles']['program_load'], 'loader cycle sum')
        loads.append(events)
        totals.append(dict(trace=stats))
    for ordinal,(old,new) in enumerate(zip(*roots_by_side, strict=True)):
        stores = [images(old), images(new)]
        check(stores[0].keys() == stores[1].keys(), f'changed destinations {new}')
        dma = [0,0]
        for key in stores[0]:
            logical = []
            for i,store in enumerate(stores):
                unit, raw = store[key]
                # The saved image includes deferred page-out packets. The session
                # loads a one-word reservation NOP for each two-word MEM_READ_SYNC
                # (without_compiled_mem_read_sync). Compare the original packets
                # too, so page-out semantics cannot disappear from this audit.
                loaded = len(raw)
                if unit == 'MEM' and raw[0] & 15 != 7:
                    csv_file = (old if i == 0 else new)/key.removesuffix('.imem.bin')
                    with csv_file.open() as f:
                        for entry in csv.DictReader(x for x in f if not x.startswith('#')):
                            if entry['phase'] == 'execution' and entry['opcode'] == 'MEM_READ_SYNC':
                                check(entry['imem_words'] == '2', 'unexpected MEM_READ_SYNC geometry')
                                loaded -= 12
                b = (loaded+31)//32*32
                dma[i] += b
                result = totals[i].setdefault(unit,Counter())
                result.update(images=1,words=loaded//(4 if unit in ('VXM','MXM') else 12),dma_bytes=b,
                              deferred_words=(len(raw)-loaded)//12)
                if unit in ('MEM','SXM','VXM'):
                    program, stats = {'MEM':mem,'SXM':sxm,'VXM':vxm}[unit](raw)
                    result.update(stats)
                    logical.append(program)
                else:
                    logical.append(raw)
            check(logical[0] == logical[1], f'{new}/{key}: relative issue or native payload differs')
        for i in range(2):
            check(dma[i] == loads[i][ordinal][2], f'{new}: instruction bytes mismatch {dma}')
    for k, v in totals[1].items():
        if k != 'trace':
            for field in ('words','dma_bytes','images'):
                check(totals[1]['trace'][k+'_'+field] == v[field], f'{name} {k}: trace {field}')
    saving = sum(v['dma_bytes'] for k,v in totals[0].items() if k != 'trace') - sum(
        v['dma_bytes'] for k,v in totals[1].items() if k != 'trace')
    report = verify(name, pair, other_dma_saving=saving)
    for key, values in zip(('before','after'),totals):
        report[key]['physical'] = values
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.comparison.read_bytes())
    check(data, 'empty comparison')
    reports = {k:compare_images(k,v) for k,v in data.items()}
    args.out.write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n',encoding='utf8')
