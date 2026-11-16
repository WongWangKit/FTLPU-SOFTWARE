"""Compile large-hidden planar RMSNorm constants and verify physical bindings.

This is a layout regression, not numerical or complete decoder acceptance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('compile','inspector','target-config','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    target=json.loads(a.target_config.read_text())
    capacity=target['mem']['rows_per_bank'];slice_count=target['mem']['slices_per_hemisphere']
    record=dict(status='running',scope='Two sequential 32-row planar RMSNorm operators with separate resident gamma inputs; hidden4096/5120',
        numeric_passed=False,compiler_sha256=sha(a.compile),inspector_sha256=sha(a.inspector),
        target_sha256=sha(a.target_config),cases=[])
    try:
        for hidden in (4096,5120):
            folder=out/str(hidden);folder.mkdir(exist_ok=True)
            source=folder/'kernel.mlir';binary=folder/'program.ftlpu'
            tensor=f'tensor<32x{hidden}xbf16>';gamma=f'tensor<{hidden}xbf16>'
            source.write_text(f'''module {{ func.func @two_norms(%x:{tensor},%g0:{gamma},%g1:{gamma}) -> {tensor} {{
              %a = ftlpu.kernel.rms_norm %x,%g0 {{axis=1:i64,epsilon=1.0e-6:f32}} : ({tensor},{gamma}) -> {tensor}
              %b = ftlpu.kernel.rms_norm %a,%g1 {{axis=1:i64,epsilon=1.0e-6:f32}} : ({tensor},{gamma}) -> {tensor}
              return %b : {tensor}
            }}}}''')
            command=[str(a.compile.resolve()),'--input',str(source),'--input-stage','kernel',
                '--target-config',str(a.target_config.resolve()),'--output',str(binary),
                '--icu-compression','raw-macro','--common-barrier','--sxm-architecture','wide','--weight-bank','1']
            with (folder/'compile.log').open('w') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
            inspect=[str(a.inspector.resolve()),str(binary),'--physical-only']
            text=subprocess.check_output(inspect,text=True)
            (folder/'bindings.txt').write_text(text)
            bindings=[]
            for line in text.splitlines():
                if not line.startswith('binary binding '):continue
                fields=dict(re.findall(r'(\w+)=([^ ]+)',line))
                bindings.append(dict(index=int(fields['index']),access=int(fields['access']),role=fields['role'],
                    base=int(fields['base_row']),rows=int(fields['rows']),bank=int(fields['bank']),
                    hemisphere_mask=int(fields['hemisphere_mask']),slices=list(map(int,fields['slices'].split(',')))))
            weights=[b for b in bindings if b['access']==0 and b['role']=='weight']
            assert len(weights)==2,weights
            assert {b['bank'] for b in weights}=={0,1},weights
            for weight in weights:
                # Two byte-plane pairs are the chosen compact resident layout.
                assert len(weight['slices'])==4 and weight['rows']==(hidden+1)//2,weight
                assert 0<=weight['base'] and weight['base']+weight['rows']<=capacity,weight
                assert all(0<=s<slice_count for s in weight['slices']),weight
                for other in bindings:
                    if other is weight or other['bank']!=weight['bank']:continue
                    overlap=(other['hemisphere_mask'] & weight['hemisphere_mask']) and set(other['slices']) & set(weight['slices'])
                    rows_overlap=weight['base']<other['base']+other['rows'] and other['base']<weight['base']+weight['rows']
                    assert not (overlap and rows_overlap),(weight,other)
            record['cases'].append(dict(hidden=hidden,status='compiled_binding_verified',
                command=command,inspect_command=inspect,program_sha256=sha(binary),resident_gamma_bindings=weights))
        record['status']='compiled_binding_verified'
    except Exception as error:
        record.update(status='failed',error=str(error));raise
    finally:
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record))


if __name__=='__main__':main()
