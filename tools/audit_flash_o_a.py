"""Validate the grouped O_A extension using recorded runtime data only."""
import argparse
import hashlib
import json
from pathlib import Path

from audit_flash_mem_transport import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--baseline', type=Path, required=True)
    args = parser.parse_args()
    folder, baseline = args.directory.resolve(), args.baseline.resolve()
    current = json.loads((folder/'summary.json').read_text())
    previous = json.loads((baseline/'summary.json').read_text())
    assert current['status'] == previous['status'] == 'passed'
    assert current['signatures']['target'] == previous['signatures']['target']
    for field in ('precision', 'input_sha256', 'gamma_sha256', 'limits', 'batch', 'sequence'):
        assert current[field] == previous[field], field
    for name, digest in previous['weight_sha256'].items():
        assert current['weight_sha256'][name] == digest, name
    old_names, new_names = list(previous['outputs']), list(current['outputs'])
    assert new_names[:-1] == old_names and new_names[-1] == 'o_a'
    outputs = []
    for index, name in enumerate(old_names):
        old = (baseline/f'actual.{index}.bin').read_bytes()
        new = (folder/f'actual.{index}.bin').read_bytes()
        assert old == new, f'prefix output changed: {name}'
        outputs.append(dict(name=name, bit_identical=True, sha256=hashlib.sha256(new).hexdigest()))
    transport = audit(folder)
    before = json.loads((baseline/'mem_to_mem_audit.json').read_text())
    old_domains = [d for d in transport['domains'] if not d['phase'].startswith('o_a.')]
    assert len(old_domains) == before['aggregate']['pure_copy_domains']
    for field in ('payload_read_bytes', 'payload_write_bytes'):
        assert sum(d[field] for d in old_domains) == before['aggregate'][field]
    copies = [d for d in transport['domains'] if d['phase'].startswith('o_a.')]
    assert copies and all(d['reason'] == 'projection_remote_replication' and not d.get('local_tap') for d in copies)
    expected = 32*32768*2  # One missing hemisphere copy of each BF16 activation.
    assert sum(d['payload_read_bytes'] for d in copies) == expected
    assert sum(d['payload_write_bytes'] for d in copies) == expected
    plan = json.loads((folder/'graph_plan.json').read_text())
    nodes = [n for n in plan['nodes'] if n['name'].startswith('o_a.group')]
    assert nodes
    def runtime(cycle):
        cycle += current['timing']['initial_ingress_cycles']
        for wait in transport['cycle_mapping']['page_ready_waits']:
            if cycle >= wait['start']:
                cycle += wait['end']-wait['start']
        return cycle
    result = dict(status='passed', scope=current['scope'],
        comparison_scope='Same executed prefix plus O_A; not an equal-scope speedup comparison.',
        same_prefix_inputs_weights_precision_target=True, unchanged_prefix_outputs=outputs,
        toolchain_before={k: previous['signatures'][k] for k in ('compiler', 'runner', 'exporter')},
        toolchain_after={k: current['signatures'][k] for k in ('compiler', 'runner', 'exporter')},
        o_a_metrics=current['metrics']['o_a'],
        o_a_runtime_start=runtime(min(n['nominal_start'] for n in nodes)),
        o_a_runtime_end_exclusive=runtime(max(n['nominal_end'] for n in nodes)),
        timing_before=previous['timing'], timing_after=current['timing'],
        additional_compute_cycles=current['timing']['invocation_excluding_weight_page_wait_cycles']-
            previous['timing']['invocation_excluding_weight_page_wait_cycles'],
        pure_copy_traffic=transport['aggregate'],
        additional_copy_read_bytes=expected, additional_copy_write_bytes=expected,
        copy_policy='Native local words read directly; only missing remote words replicated once per full-K page family.',
        runtime_pipeline=current['runtime_pipeline'], runtime_icu_index=current['runtime_icu_index'],
        remaining='O_B output projection, mHC integration, FFN and complete decoder/model are outside this test.')
    runtime_image = (folder/'actual.runtime.ftlpu').read_bytes()
    result['transport_overlap_proof_budget_fallback'] = b'c2c.serial_fallback.proof_work_bound' in runtime_image
    if result['transport_overlap_proof_budget_fallback']:
        result['performance_limitation'] = ('The executed binary records c2c.serial_fallback.proof_work_bound: '
            'the optional static overlap analysis exceeded its work bound, so transport uses drained common stops. '
            'The measured external wait is included; no hardware or analysis limits were relaxed.')
    (folder/'mem_to_mem_audit.json').write_text(json.dumps(transport, indent=2)+'\n')
    (folder/'o_a_validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'unchanged_prefix_outputs'}, indent=2))


if __name__ == '__main__':
    main()
