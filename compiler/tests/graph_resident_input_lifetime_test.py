"""Protect an immutable input through a later real scheduled consumer.

Inspect actual MEM read/write domains, including intermediate operators. This
does not treat a pass as model numerical acceptance or cover dynamic DMA.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from graph_retained_projection_lifetime_test import INTEGER, address_bounds, domain


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('program', 'schedule', 'graph-plan', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--binding', required=True)
    p.add_argument('--consumer', required=True)
    a = p.parse_args()
    plan = json.loads(a.graph_plan.read_text())
    consumer = next(n for n in plan['nodes'] if n['name'] == a.consumer)
    binding = None
    with a.schedule.open(encoding='utf-8') as source:
        for line in source:
            if 'ftlpu.schedule.binding ' in line and 'name = "' + a.binding + '"' in line:
                assert 'access = "input"' in line
                fields = {key: int(value) for key, value in INTEGER.findall(line)}
                sides = {'east': (0,), 'west': (1,), 'both': (0, 1)}[
                    re.search(r'hemisphere = "(\w+)"', line)[1]]
                slices = [int(v.strip()) for v in re.search(r'slices = \[([^]]+)\]', line)[1].split(',')]
                binding = dict(name=a.binding, bank=fields['bank'], base_row=fields['base_row'],
                               rows=fields['instruction_count'], sides=sides, slices=slices)
                break
    assert binding, 'missing named input binding'
    queues = {(side, sl, binding['bank']) for side in sides for sl in slices}
    lo, hi = binding['base_row'], binding['base_row'] + binding['rows']
    last_read, writes = {}, []
    with a.schedule.open(encoding='utf-8') as source:
        for number, line in enumerate(source, 1):
            if 'ftlpu.schedule.mem_transfer' not in line:
                continue
            fields = {key: int(value) for key, value in INTEGER.findall(line)}
            queue = (fields['hemisphere'], fields['slice'], fields.get('bank', 0))
            if queue not in queues:
                continue
            low, high = address_bounds(fields)
            if max(lo, low) >= min(hi, high):
                continue
            if 'opcode = "read"' in line:
                if not consumer['nominal_start'] <= fields['cycle'] <= consumer['nominal_end']:
                    continue
                for cycle, row in domain(fields):
                    if lo <= row < hi:
                        key = (*queue, row)
                        last_read[key] = max(last_read.get(key, -1), cycle)
            elif 'opcode = "write' in line and fields['cycle'] < consumer['nominal_end']:
                writes.append((number, queue, fields))
    assert len(last_read) == len(queues) * binding['rows'], ('incomplete consumer reads', len(last_read))
    conflicts = []
    for number, queue, fields in writes:
        selected = [(cycle, row, last_read.get((*queue, row), -1)) for cycle, row in domain(fields)]
        selected = [x for x in selected if x[0] < x[2]]
        if selected:
            conflicts.append(dict(line=number, hemisphere=queue[0], slice=queue[1], bank=queue[2],
                                  write_domain=fields, overlapping_writes=len(selected),
                                  first=selected[0], last=selected[-1]))
    result = dict(status='failed' if conflicts else 'passed', numeric_passed=False,
                  scope='Actual compiled MEM writes versus immutable input until each word last consumer read; dynamic DMA not included',
                  binding=binding, consumer=a.consumer, consumer_words_read=len(last_read),
                  overlapping_write_domains=len(conflicts),
                  overlapping_writes=sum(c['overlapping_writes'] for c in conflicts), conflicts=conflicts)
    for name in ('program', 'schedule', 'graph_plan'):
        path = getattr(a, name)
        digest = hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        result[name + '_sha256'] = digest.hexdigest()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'consumer_words_read',
                                                'overlapping_write_domains', 'overlapping_writes')}))
    if conflicts:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
