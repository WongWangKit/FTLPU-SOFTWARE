"""Test-only passive MEM/SR copy fixture."""
from __future__ import annotations
import json
import re
import numpy as np


def split_fields(text):
    fields, start, depth, quoted = [], 0, 0, False
    for i, char in enumerate(text):
        if char == '"': quoted = not quoted
        if quoted: continue
        if char in "{[": depth += 1
        if char in "}]": depth -= 1
        if char == ',' and depth == 0:
            fields.append(text[start:i].strip()); start = i + 1
    if text[start:].strip(): fields.append(text[start:].strip())
    return fields


def parse_attr(text):
    text = text.strip()
    if text.startswith('{'):
        return {k.strip(): parse_attr(v) for k, v in
                (field.split('=', 1) for field in split_fields(text[1:-1]))}
    if text.startswith('['): return [parse_attr(v) for v in split_fields(text[1:-1])]
    if text.startswith('"'): return json.loads(text)
    if text in ('true', 'false'): return text == 'true'
    number = text.split(':')[0].strip()
    return float(number) if any(c in number.lower() for c in ('.', 'e')) else int(number)


def attr(value, array=False):
    if isinstance(value, dict): return '{' + ', '.join(f'{k} = {attr(v)}' for k, v in value.items()) + '}'
    if isinstance(value, list): return '[' + ', '.join(attr(v, True) for v in value) + ']'
    if isinstance(value, str): return json.dumps(value)
    if isinstance(value, bool): return str(value).lower()
    if isinstance(value, float): return f'{value:.9e} : f32'
    return str(int(value)) + ('' if array else ' : i64')


class Schedule:
    def __init__(self, target):
        self.target = target
        self.lines, self.counter, self.cursor = [], 0, 64
        self.slices = target['memory']['slices_per_hemisphere']
        self.group = target['streams']['mem_slices_per_register_group']
        self.period = 32 // target['throughput']['mem_read_bytes_per_cycle']
        self.raw_sr_copies=True

    def mem(self, cycle, placement, plane, opcode, address, stream, counts=(1,1,1), strides=(0,0,0), intervals=(1,1,1)):
        values = dict(cycle=int(cycle), hemisphere=int(placement['hemisphere']=='west'),
            slice=placement['slices'][plane], bank=placement.get('bank',0), opcode=opcode,
            address=int(address), packed_stream=stream, repeat_count=counts[0], repeat_interval=intervals[0],
            address_stride=strides[0], wave_count=counts[1], wave_interval=intervals[1], wave_address_stride=strides[1],
            group_count=counts[2], group_interval=intervals[2], group_address_stride=strides[2])

        self.lines.append(f'ftlpu.schedule.mem_transfer {attr(values)}')

    def scalar_domain(self, source, dest, src_offset, dst_offset, counts, src_strides, dst_strides):
        if not self.raw_mem_domain(source, dest, src_offset, dst_offset, counts, src_strides, dst_strides):
            raise ValueError("copy requires a C++ Kernel plan for routing or precision conversion")

    def raw_mem_domain(self,source,dest,src_offset,dst_offset,counts,src_strides,dst_strides):
        """Copy bytes through directed SR links; no VALU configuration/cast.

        Same-fabric copies require a reachable downstream MEM boundary.
        Cross-fabric copies use the passive bridge at the MEM boundary.
        Streams 20..23 avoid the active RMSNorm/Conv operand channels, including
        the mirrored RMSNorm channels 16..19. Paging sees the MEM SR usage.
        """
        if len(source['slices'])!=len(dest['slices']):return False
        paths=[]
        for plane,(src,dst) in enumerate(zip(source['slices'],dest['slices'])):
            sg,dg=src//self.group,dst//self.group
            if source['hemisphere']!=dest['hemisphere']:
                read_stream=52+plane;write_stream=20+plane
                latency=sg+dg+2  # MEM boundary and passive SR bridge, no ALU traversal
            elif sg<dg:
                read_stream=write_stream=20+plane;latency=dg-sg
            elif sg>dg:
                read_stream=write_stream=52+plane;latency=sg-dg
            else:return False # no same-column U-turn link
            paths.append((read_stream,write_stream,latency))
        start=self.cursor+32
        intervals=(self.period,counts[0]*self.period,counts[0]*counts[1]*self.period)
        for plane,(read_stream,write_stream,latency) in enumerate(paths):
            self.mem(start,source,plane,'read',source['base_row']+src_offset,read_stream,counts,src_strides,intervals)
            self.mem(start+latency,dest,plane,'write',dest['base_row']+dst_offset,write_stream,counts,dst_strides,intervals)
        self.cursor=start+int(np.prod(counts))*self.period+max(p[2] for p in paths)+96
        return True

    def module(self, bindings, arguments=()):
        args=', '.join(arguments)
        return 'module attributes {ftlpu.target = '+attr(self.target)+'} {\nfunc.func @resident('+args+') {\n'+\
            '\n'.join(bindings+self.lines)+ '\nreturn\n}\n}\n'


def CompiledType(shape,dtype):
    return 'tensor<'+'x'.join(map(str,shape))+'x'+dtype+'>'
