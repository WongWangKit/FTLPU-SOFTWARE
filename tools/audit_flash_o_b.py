"""Verify the real-weight O_B extension against the executed O_A prefix."""
import argparse,hashlib,json
from pathlib import Path
from audit_flash_mem_transport import audit

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--baseline',type=Path,required=True);a=p.parse_args()
    d,b=a.directory.resolve(),a.baseline.resolve()
    s=json.loads((d/'summary.json').read_text());old=json.loads((b/'summary.json').read_text())
    assert s['status']==old['status']=='passed'
    for key in ('input_sha256','gamma_sha256','precision','limits','sequence'):assert s[key]==old[key],key
    assert s['signatures']['target']==old['signatures']['target']
    for key,value in old['weight_sha256'].items():assert s['weight_sha256'][key]==value
    assert list(s['outputs'])==[*old['outputs'],'o_b']
    checks=[]
    for i,name in enumerate(old['outputs']):
        x=(d/f'actual.{i}.bin').read_bytes();assert x==(b/f'actual.{i}.bin').read_bytes(),name
        checks.append(dict(name=name,bit_identical=True,sha256=hashlib.sha256(x).hexdigest()))
    t=audit(d);(d/'mem_to_mem_audit.json').write_text(json.dumps(t,indent=2)+'\n')
    plan=json.loads((d/'graph_plan.json').read_text());nodes=[n for n in plan['nodes'] if n['name'].startswith('o_b.')]
    tasks=[x for n in nodes for x in n['native_projections']]
    assert sum(x['n'] for x in tasks)==5120 and all(x['m']==32 and x['k']==8192 for x in tasks)
    assert all(n['projection_input_reused'] or any(p.get('strategy')=='projection_native_addresses'
        and p.get('replica_reused') for p in n.get('access_plans',[])) for n in nodes[1:])
    assert plan['native_output_archive_copies']==0
    assert b'c2c.serial_fallback.proof_work_bound' not in (d/'actual.runtime.ftlpu').read_bytes()
    def runtime(c):
        c+=s['timing']['initial_ingress_cycles']
        for w in t['cycle_mapping']['page_ready_waits']:
            if c>=w['start']:c+=w['end']-w['start']
        return c
    result=dict(status='passed',scope=s['scope'],unchanged_prefix_outputs=checks,o_b_metrics=s['metrics']['o_b'],
        o_b_runtime_start=runtime(min(n['nominal_start'] for n in nodes)),o_b_runtime_end=runtime(max(n['nominal_end'] for n in nodes)),
        timing_before=old['timing'],timing_after=s['timing'],comparison_scope='Same prefix extended by O_B; not an equal-scope speedup comparison.',
        o_b_transports=[x for x in t['domains'] if x['phase'].startswith('o_b.')],transport_overlap_proof_budget_fallback=False,
        remaining='mHC input is a fixture; no mHC post, FFN, cache writeback, or complete decoder/model test.')
    (d/'o_b_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('unchanged_prefix_outputs','o_b_transports')},indent=2))
if __name__=='__main__':main()
