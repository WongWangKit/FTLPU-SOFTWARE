"""Check the executed DDR rows and compare matched cold-attention programs."""
import argparse
from bisect import bisect_left
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def load(path):
    return json.loads(path.read_text())


def dma_strides(folder, base):
    # Runtime trace entries report each issued packet's PC, address and count.
    # Obtain its in-packet DDR stride from the two exported 96-bit ICU words.
    result = {}
    for side in ('E', 'W'):
        path = folder/'runtime_icu_programs'/'all_c2c_and_last_consumer'/f'c2c_dma_{side}.icu.csv'
        with path.open(newline='') as f:
            words = {}
            for r in csv.DictReader(line for line in f if not line.startswith('#')):
                if r['phase'] != 'pre_execution':
                    continue
                pc = int(r['pc_word'])
                word = int(r['raw_words'], 16)
                if not word >> 95:
                    words[r['load_id'], pc] = word
                    continue
                addr = word & ((1 << 64) - 1)
                if addr < base:
                    continue
                first = words[r['load_id'], pc-1]
                key = (side, pc-1, addr, ((first >> 7) & 65535) + 1)
                stride = (first >> 23) & 65535
                assert stride > 0 and result.setdefault(key, stride) == stride
    return result


def dma_rows(folder):
    report = load(folder / 'summary.json')
    assert report['status'] == 'passed'
    with (folder / 'kv_ingress.plan').open() as plan:
        base = int(plan.readline().split()[2])
    width = report['width'] * 2
    strides = dma_strides(folder, base)
    starts = {}
    events = []
    with (folder / 'runtime.pipeline.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            detail = r['detail']
            if r['resource'] == 'Session.Invocation':
                query = re.search(r'\bname=query(\d+)\b', detail)
                if query:
                    starts[int(query[1])] = int(r['start'])
            if not r['resource'].endswith('.DMA'):
                continue
            source = re.search(r'\bddr4=(\d+)', detail)
            if not source or int(source[1]) < base:
                continue
            ddr = int(source[1])
            address = ddr - base
            count = int(re.search(r'\bvectors=(\d+)', detail)[1])
            pc = int(re.search(r'\bpc=(\d+)', detail)[1])
            stride = strides[r['resource'].split('.')[1], pc, ddr, count]
            assert r['induction'] == 'none' and address % 32 == 0
            assert address % width + (count-1)*stride + 32 <= width
            for outer in range(int(r['outer_count'])):
                for inner in range(int(r['inner_count'])):
                    if not outer and not inner and int(r['skip_first']):
                        continue
                    cycle = int(r['start']) + outer * int(r['outer_interval']) + inner * int(r['inner_interval'])
                    events.append((cycle, address, count, stride))
    launches = [starts[q] for q in range(report['tokens'])]
    assert launches == sorted(launches)
    actual = [Counter() for _ in launches]
    for cycle, address, count, stride in events:
        # The C2C bootstrap finishes before the corresponding query launches.
        q = bisect_left(launches, cycle)
        for vector in range(count):
            actual[q][address + vector*stride] += 1
    wanted = [Counter() for _ in launches]
    with (folder / 'selected_addresses.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            address = int(r['ddr_address']) - base
            for offset in range(0, width, 32):
                wanted[int(r['query'])][address + offset] += 1
    assert actual == wanted, f'C2C DMA vectors disagree with requested KV rows in {folder}'
    return [{address // width for address in vectors} for vectors in actual]


def compare_device_selection(root):
    """Compare DMA observations with the control and compare actual instruction images."""
    from deepseek_v41_sparse_attention_test import executed_indices
    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()

    report = {}
    for name, device, control in [
        ('17_to_6', 'pruning_one_dma_v', 'pruning_one_control_v'),
        ('513_to_512', 'pruning_k512_dma_v', 'pruning_k512_v'),
    ]:
        variants = []
        observed = []
        for variant in (0, 1):
            run, reference = root/(device+str(variant)), root/(control+str(variant))
            new, old = [load(d/'summary.json') for d in (run, reference)]
            assert new['status'] == old['status'] == 'passed'
            assert new['selection_mode'] == 'device_indexed_dma' and old['selection_mode'] == 'device_topk'
            assert new['target_sha256'] == old['target_sha256']
            assert new['runtime']['index_readback_cycles'] == new['runtime']['index_readback_logical_bytes'] == 0
            assert new['runtime']['index_store_cycles'] > 0 and old['runtime']['index_readback_cycles'] > 0
            assert new['runtime']['table_address_plan_us'] == new['runtime']['index_address_decode_us'] == 0
            for filename in ('scores.bin', 'window_kv.bin', 'global_kv.bin', 'query0.bin','requests.txt'):
                assert digest(run/filename) == digest(reference/filename)
            t,d,w,c,pos,_,ratio,k = map(int,(run/'requests.txt').read_text().split())
            with (run/'kv_ingress.plan').open() as f:
                index_base = int(f.readline().split()[3])
            ids = executed_indices(run/'runtime.pipeline.csv',t,min(k,c),d,w,c,k,pos,ratio,index_base)
            np.testing.assert_array_equal(ids,np.load(reference/'actual.indices.npy'))
            assert (run/'actual.context0.bin').read_bytes() == (reference/'actual.context0.bin').read_bytes()
            assert digest(run/'invocation_programs/invocation2.ftlpu') == digest(reference/'invocation_programs/invocation1.ftlpu')
            observed.append({int(value)-w for value in ids[0]})
            with (run/'runtime.pipeline.csv').open(newline='') as f:
                index_fetches=sum(int(row['inner_count'])*int(row['outer_count'])-int(row['skip_first'])
                                  for row in csv.DictReader(f) if row['resource']=='C2C.IndexResolved')
            variants.append(dict(device_cycles=new['timing']['trace_end_exclusive'],
                                 control_cycles=old['timing']['trace_end_exclusive'],
                                 index_store_cycles=new['runtime']['index_store_cycles'],
                                 index_ddr_read_commands=index_fetches,index_ddr_read_bytes=index_fetches*32,
                                 kv_ingress_cycles=new['runtime']['table_input_cycles'],
                                 control_kv_ingress_cycles=old['runtime']['table_input_cycles'],
                                 relative_l2=new['metrics']['context']['relative_l2']))
        a,b = (root/(device+str(v)) for v in (0,1))
        for filename in ('kv_ingress.plan','topk/program.ftlpu','index_store.ftlpu',
                         'invocation_programs/invocation0.ftlpu','invocation_programs/invocation2.ftlpu'):
            assert digest(a/filename) == digest(b/filename), filename
        assert observed[0] != observed[1]
        assert (a/'actual.context0.bin').read_bytes() != (b/'actual.context0.bin').read_bytes()
        assert digest(a/'scores.bin') != digest(b/'scores.bin')
        report[name] = dict(context_bit_exact=True, indices_exact=True, both_half_tables_verified=True,
                            identical_instructions=True, only_in_v0=sorted(observed[0]-observed[1]),
                            only_in_v1=sorted(observed[1]-observed[0]),variants=variants)
    batch,control=root/'pruning_seq32_dma_v0',root/'pruning'
    new,old=(load(p/'summary.json') for p in (batch,control))
    assert new['status']==old['status']=='passed' and new['tokens']==old['tokens']==32
    assert new['target_sha256']==old['target_sha256']
    np.testing.assert_array_equal(np.load(batch/'dma.indices.npy'),np.load(control/'actual.indices.npy'))
    for q in range(32):
        assert (batch/f'actual.context{q}.bin').read_bytes()==(control/f'actual.context{q}.bin').read_bytes()
    from import_hf_decoder_layer import bf16_bits
    handoff=root/'producer_handoff'
    live=load(handoff/'summary.json')
    assert live['status']=='passed' and live['runtime']['index_readback_logical_bytes']==0
    reference_files=[(Path(p),v) for p,v in live['device_fixture_sha256'].items()
                     if Path(p).name=='actual.global_kv.npy']
    assert len(reference_files)==1
    reference_file,reference_hash=reference_files[0]
    if not reference_file.is_absolute() and not reference_file.exists():
        reference_file=Path(__file__).resolve().parents[2]/reference_file
    assert digest(reference_file)==reference_hash
    bits=bf16_bits(np.load(reference_file)).astype('<u2')
    expected=bits.view('u1').reshape(len(bits),2,256,2).transpose(1,0,3,2).tobytes()
    assert (handoff/'observed_global_halves.bin').read_bytes()==expected
    output=dict(status='passed',cases=report,seq32=dict(queries=32,context_bit_exact=True,
                indices_exact=True,device_cycles=new['timing']['trace_end_exclusive'],
                control_cycles=old['timing']['trace_end_exclusive']),
                producer_handoff=dict(cache_bit_exact=True,cache_bytes=len(expected),rows=len(bits),
                    device_cycles=live['timing']['trace_end_exclusive'],context=live['metrics']['context'],
                    global_fp4_difference=live['global_fp4_difference']))
    (root/'device_indexed_comparison.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layer', type=Path)
    p.add_argument('--sparse', type=Path, required=True)
    p.add_argument('--device-indexed', action='store_true')
    a = p.parse_args()
    if a.device_indexed:
        compare_device_selection(a.sparse)
        return
    if not a.layer:p.error('--layer is required for the cold-attention comparison')
    fixed = a.layer / 'connected' / 'core'
    control = a.layer / 'index_readback_control'
    np.testing.assert_array_equal(np.load(fixed/'actual.context.npy'), np.load(control/'actual.context.npy'))
    assert dma_rows(fixed) == dma_rows(control)
    new, old = [load(d/'summary.json') for d in (fixed, control)]
    assert new['selection_mode'] == 'static_causal_ranges' and old['selection_mode'] == 'device_topk'
    assert new['target_sha256'] == old['target_sha256']
    assert new['device_fixture_sha256'] == old['device_fixture_sha256']
    assert new['programs'] == {k:v for k,v in old['programs'].items() if Path(k).parts[0] != 'topk'}
    result = dict(status='passed', same_query_programs=True, context_bit_exact=True,
                  same_executed_kv_vectors=True, linked=new['timing'], readback_control=old['timing'],
                  cycles_saved=old['timing']['trace_end_exclusive'] - new['timing']['trace_end_exclusive'],
                  dynamic={})
    for name, left, right in [('K6','pruning','pruning_changed_scores'),
                              ('K512','pruning_k512_v0','pruning_k512_v1')]:
        left, right = a.sparse/left, a.sparse/right
        ma, mb = [load(d/'compiled_manifest.json') for d in (left,right)]
        assert ma['programs'] == mb['programs'] and ma['scores_sha256'] != mb['scores_sha256']
        rows_a, rows_b = dma_rows(left), dma_rows(right)
        changed = [x != y for x,y in zip(rows_a,rows_b,strict=True)]
        output_changed = np.any(np.load(left/'actual.context.npy') != np.load(right/'actual.context.npy'), axis=(1,2))
        assert any(changed) and np.all(output_changed[changed])
        result['dynamic'][name] = dict(queries=len(changed),changed_ddr_row_sets=sum(changed),
            identical_programs=True, first_query_only_in_a=sorted(rows_a[0]-rows_b[0]),
            first_query_only_in_b=sorted(rows_b[0]-rows_a[0]))
    (fixed/'ingress_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
