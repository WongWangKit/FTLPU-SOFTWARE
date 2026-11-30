"""Verify physical ROUTE_DISPATCH weight and scale selection with real checkpoint page samples."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from deepseek_v41_qkv_reference import REVISION
from deepseek_v41_routed_expert_test import RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--token', type=int, help='Zero-based token; default is the entire S32 route')
    args = parser.parse_args()
    base = RESULTS/'deepseek_v41_flash_layer1_moe_prefill'
    old = RESULTS/'deepseek_v41_flash_layer1_routed_expert_prefill/weights'
    router = RESULTS/'deepseek_v41_flash_layer1_router_prefill'
    report = json.loads((router/'summary.json').read_text())
    assert report['status']=='passed' and report['revision']==REVISION
    size, seq = report['experts'], report['sequence']
    if args.token is not None and not 0 <= args.token < seq:
        parser.error('token outside the recorded route')
    # A static table describes every checkpoint currently installed. No input ID
    # is used to create the command sequence, populate the table, or choose a task.
    installed = [old, *sorted((base/'weights').glob('expert_*'))]
    rows = {role:np.zeros((size,64),'u1') for role in ('w1','w3','w2')}
    present = np.zeros(size,'u1')
    for directory in installed:
        provenance = directory/'provenance.json'
        if not provenance.exists():
            continue
        m = json.loads(provenance.read_text())
        assert m['layer']==1 and m['revision']==REVISION and not m.get('shared')
        expert = m['expert']
        assert not present[expert]
        for role, catalog in rows.items():
            for plane, field in enumerate(('weight','scale')):
                entry = m['tensors'][role+'.'+field]
                raw = (directory/entry['file']).read_bytes()
                assert hashlib.sha256(raw).hexdigest()==entry['sha256']
                catalog[expert,32*plane:32*(plane+1)]=np.frombuffer(raw[:32],'u1')
        present[expert]=1
    # Two segments for each installed expert plus a poisoned entry for missing ones.
    if 2*(1+int(present.sum())) > 256:
        raise ValueError('Physical weight descriptor RAM cannot hold this sample catalog')
    out = base/('dispatch_seq'+str(seq) if args.token is None else 'dispatch_token'+str(args.token))
    tools = args.build.resolve()/'runtime'
    results = {}
    for role, catalog in rows.items():
        part = out/role
        part.mkdir(parents=True, exist_ok=True)
        catalog.tofile(part/'catalog.bin')
        present.tofile(part/'present.bin')
        (part/'dispatch.json').unlink(missing_ok=True)
        subprocess.run([tools/'expert_row_io_test.exe',router,part,'dispatch-pages',
                        str(-1 if args.token is None else args.token)],check=True)
        subprocess.run([tools/'ftlpu_icu_program_export.exe',part/'program.ftlpu',part/'runtime_icu_programs',
                        '--compute-imem-segments'],check=True)
        results[role] = json.loads((part/'dispatch.json').read_text())
    programs = {hashlib.sha256((out/r/'program.ftlpu').read_bytes()).hexdigest() for r in rows}
    assert len(programs)==1
    summary = dict(scope='Physical RCU import/plan/dispatch, DDR load and per-assignment verification of '
                         '32 packed weight bytes and 32 E8M0 scale bytes for each projection. FFN compute is separate.',
                   revision=REVISION, layer=1, catalog_experts=int(present.sum()), projections=results,
                   program_sha256=programs.pop(), numerical_expert_compute=False, status='passed')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':
    main()
