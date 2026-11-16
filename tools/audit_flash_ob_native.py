"""Compare the executed native-address O_B path against its saved baseline."""
import argparse
import json
from pathlib import Path
from audit_flash_mem_transport import audit

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('directory',type=Path)
a=p.parse_args();d=a.directory;b=d/'baseline_before_ob_native'
s=json.loads((d/'summary.json').read_text());old=json.loads((b/'summary.json').read_text())
assert s['status']==old['status']=='passed'
for key in ('outputs','precision','limits','input_sha256','gamma_sha256','weight_sha256'):
    assert s[key]==old[key],key
assert s['signatures']['target']==old['signatures']['target']
for i,name in enumerate(s['outputs']):
    assert (d/f'actual.{i}.bin').read_bytes()==(b/f'actual.{i}.bin').read_bytes(),name
t=audit(d)
(d/'mem_to_mem_audit.json').write_text(json.dumps(t,indent=2)+'\n')
copies=[x for x in t['domains'] if x['phase'].startswith('o_b.')]
assert sum(x['payload_read_bytes'] for x in copies)==524288
assert sum(x['payload_write_bytes'] for x in copies)==524288
assert all(x['reason']=='projection_remote_replication' for x in copies)
assert s['timing']['cold_cycles_through_compute']<old['timing']['cold_cycles_through_compute']
r=dict(status='passed',bit_identical_outputs=list(s['outputs']),timing_before=old['timing'],
       timing_after=s['timing'],o_b_copy_read_bytes=524288,o_b_copy_write_bytes=524288,
       limitation='Local layout copies removed; missing remote K halves are replicated once and reused by all O_B pages.')
(d/'ob_native_validation.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))
