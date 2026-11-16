"""Compare executed SWA-prefix runs with identical compiled computation and data."""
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
    for key in ('kernel','program','target','compiler'):
        assert current['signatures'][key]==previous['signatures'][key],key
    for key in ('scope','precision','input_sha256','gamma_sha256','weight_sha256','limits','batch','sequence','outputs'):
        assert current[key]==previous[key],key
    outputs=[]
    for index,name in enumerate(current['outputs']):
        old=(baseline/f'actual.{index}.bin').read_bytes()
        new=(folder/f'actual.{index}.bin').read_bytes()
        assert old==new,name
        outputs.append(dict(name=name,bit_identical=True,sha256=hashlib.sha256(new).hexdigest()))
    before=json.loads((baseline/'mem_to_mem_audit.json').read_text())
    after=audit(folder)
    assert before['aggregate']==after['aggregate'],'computation transport volume changed'
    assert b'c2c.serial_fallback.proof_work_bound' in (baseline/'actual.runtime.ftlpu').read_bytes()
    assert b'c2c.serial_fallback.proof_work_bound' not in (folder/'actual.runtime.ftlpu').read_bytes()
    for field in ('invocation_excluding_weight_page_wait_cycles','initial_ingress_cycles','diagnostic_readback_cycles'):
        assert current['timing'][field]==previous['timing'][field],field
    assert current['timing']['weight_page_wait_cycles']<previous['timing']['weight_page_wait_cycles']
    result=dict(status='passed',scope=current['scope'],same_compiled_program_inputs_weights_target_precision=True,
        outputs=outputs,timing_before=previous['timing'],timing_after=current['timing'],
        cold_cycles_saved=previous['timing']['cold_cycles_through_compute']-current['timing']['cold_cycles_through_compute'],
        cold_speedup=previous['timing']['cold_cycles_through_compute']/current['timing']['cold_cycles_through_compute'],
        analysis_budget=8_000_000,transport_overlap_proof_budget_fallback=False,
        unchanged_mem_transports=after['aggregate'],
        runtime_pipeline=current['runtime_pipeline'],runtime_icu_index=current['runtime_icu_index'])
    (folder/'mem_to_mem_audit.json').write_text(json.dumps(after,indent=2)+'\n')
    (folder/'prefetch_overlap_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='outputs'},indent=2))


if __name__=='__main__':main()
