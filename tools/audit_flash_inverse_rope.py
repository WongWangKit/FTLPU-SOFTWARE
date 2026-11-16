"""Verify the SWA-prefix extension against the previously executed prefix."""
import argparse
import hashlib
import json
from pathlib import Path

from audit_flash_mem_transport import audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--baseline',type=Path,required=True)
    args=parser.parse_args()
    folder,baseline=args.directory.resolve(),args.baseline.resolve()
    current=json.loads((folder/'summary.json').read_text())
    previous=json.loads((baseline/'summary.json').read_text())
    assert current['status']==previous['status']=='passed'
    assert current['signatures']['target']==previous['signatures']['target']
    for field in ('precision','input_sha256','weight_sha256','gamma_sha256','limits','batch','sequence'):
        assert current[field]==previous[field],field
    old_names=list(previous['outputs']);new_names=list(current['outputs'])
    assert new_names[:-1]==old_names and new_names[-1]=='context_inverse_rope_out'
    outputs=[]
    for index,name in enumerate(old_names):
        old=(baseline/f'actual.{index}.bin').read_bytes()
        new=(folder/f'actual.{index}.bin').read_bytes()
        assert old==new, f'prefix output changed: {name}'
        outputs.append(dict(name=name,bit_identical=True,sha256=hashlib.sha256(new).hexdigest()))
    transport=audit(folder)
    assert transport['aggregate']==json.loads((baseline/'mem_to_mem_audit.json').read_text())['aggregate']
    (folder/'mem_to_mem_audit.json').write_text(json.dumps(transport,indent=2)+'\n')
    plan=json.loads((folder/'graph_plan.json').read_text())
    rotary=[n for n in plan['nodes'] if n['name'].startswith('context_inverse_rope.') and n.get('native_planar_rotary')]
    assert rotary and sum(n['transpose_input_vectors'] for n in rotary)==32*64*2
    def runtime(cycle):
        cycle+=current['timing']['initial_ingress_cycles']
        for wait in transport['cycle_mapping']['page_ready_waits']:
            if cycle>=wait['start']:cycle+=wait['end']-wait['start']
        return cycle
    result=dict(status='passed',scope=current['scope'],same_prefix_inputs_weights_precision_target=True,
        unchanged_prefix_outputs=outputs,inverse_metrics=current['metrics'][new_names[-1]],
        inverse_runtime_start=runtime(min(n['start'] for n in rotary)),
        inverse_runtime_end_exclusive=runtime(max(n['end'] for n in rotary)),
        inverse_scheduled_cycles=sum(n['end']-n['start'] for n in rotary),
        timing_before=previous['timing'],timing_after=current['timing'],
        additional_compute_cycles=current['timing']['invocation_excluding_weight_page_wait_cycles']-
            previous['timing']['invocation_excluding_weight_page_wait_cycles'],
        pure_copy_traffic=transport['aggregate'],additional_copy_bytes=0,
        runtime_pipeline=current['runtime_pipeline'],runtime_icu_index=current['runtime_icu_index'])
    (folder/'inverse_rope_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
