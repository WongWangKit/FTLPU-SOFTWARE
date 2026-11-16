"""Check resident Q/K/V bias against real raw-macro MEM writes during QKV.

The program must contain the compiler's qkv timeline and x4 bias bindings.
This is an instruction/address regression, not a numerical acceptance test.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('program','inspector','exporter','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)
    inspect_command=[str(args.inspector.resolve()),str(args.program.resolve()),'--physical-only']
    text=subprocess.check_output(inspect_command,text=True)
    (output/'bindings.txt').write_text(text)
    timeline=re.search(r'binary timeline name=qkv start_cycle=(\d+) end_cycle=(\d+)',text)
    assert timeline,'missing compiler QKV timeline'
    qkv_end=int(timeline[2])
    bindings=[]
    for line in text.splitlines():
        if not line.startswith('binary binding ') or 'role=bias ' not in line:continue
        fields=dict(re.findall(r'(\w+)=([^ ]+)',line))
        bindings.append(dict(name=fields['name'],base=int(fields['base_row']),rows=int(fields['rows']),
            bank=int(fields['bank']),mask=int(fields['hemisphere_mask']),
            slices=list(map(int,fields['slices'].split(',')))))
    assert bindings,'missing resident Q/K/V bias'
    icu=output/'icu'
    export_command=[str(args.exporter.resolve()),str(args.program.resolve()),str(icu)]
    subprocess.run(export_command,check=True,stdout=subprocess.PIPE,text=True)
    conflicts=[]
    examined=0
    for binding in bindings:
        for hemi,label in ((0,'E'),(1,'W')):
            if not (binding['mask'] & (1<<hemi)):continue
            for slice_id in binding['slices']:
                path=icu/f'mem_{label}_slice{slice_id:02}_bank{binding["bank"]}.icu.csv'
                with path.open() as source:
                    rows=list(csv.DictReader(line for line in source if not line.startswith('#')))
                for row in rows:
                    if 'WRITE' not in row['opcode'] or int(row['start_cycle'])>=qkv_end:continue
                    fields=dict(re.findall(r'(\w+)=([^ ]+)',row['details']))
                    assert 'address_base' in fields,(path,row)
                    assert int(row['count2'])==1,('unsupported address domain',path,row)
                    address=int(fields['address_base'])
                    is_address=int(fields.get('induction_target','0'))==1
                    strides=[int(fields.get(f'induction_stride{i}','0')) if is_address else 0 for i in (0,1)]
                    counts=[int(row[f'count{i}']) for i in (0,1)]
                    examined+=1
                    for j in range(counts[1]):
                        for i in range(counts[0]):
                            cycle=int(row['start_cycle'])+i*int(row['cycle_stride0'])+j*int(row['cycle_stride1'])
                            addr=address+i*strides[0]+j*strides[1]
                            if cycle<qkv_end and binding['base']<=addr<binding['base']+binding['rows']:
                                conflicts.append(dict(binding=binding['name'],queue=path.name,
                                    instruction=int(row['instruction']),cycle=cycle,address=addr))
    record=dict(scope='Real raw-macro MEM address domains versus resident bias during QKV; no numeric simulation',
        status='passed' if not conflicts else 'failed',numeric_passed=False,qkv_end_cycle=qkv_end,
        examined_write_domains=examined,bindings=bindings,conflicts=conflicts,
        program_sha256=hashlib.sha256(args.program.read_bytes()).hexdigest(),
        inspector_sha256=hashlib.sha256(args.inspector.read_bytes()).hexdigest(),
        exporter_sha256=hashlib.sha256(args.exporter.read_bytes()).hexdigest(),
        commands=[inspect_command,export_command])
    (output/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(status=record['status'],conflicts=len(conflicts),summary=str(output/'summary.json'))))
    assert not conflicts,f'resident bias overwritten by {len(conflicts)} MEM writes during QKV'


if __name__=='__main__':main()
