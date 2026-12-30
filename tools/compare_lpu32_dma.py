"""Compare paired LPU32 native decoder and PyTorch recurrence device runs.

Use Qwen --suite both and GDN --verify-ddr. All cycle boundaries are derived
from physical runtime traces. Startup is inside the invocation, whereas
pre-execution weight DMA may be outside it.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

from analyze_runtime_pipeline import duration, intersect, merge, read_csv, windows
from lpu32_trace_utilization import measure_trace
from model_evidence import check_qwen25_native, icu

RESOURCES = {
    'Session.Invocation', 'C2C.HostInput', 'C2C.HostOutput', 'C2C.StatePageIn',
    'C2C.StatePageOut', 'ICU.PageReadyWait', 'ICU.ProgramLoad', 'ICU.ProgramStart',
    'ICU.ImemLoadWait', 'C2C.E.Prefetch', 'C2C.W.Prefetch',
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def timeline(trace, handoff=None, *, mxms_per_hemisphere=1):
    intervals = {key: [] for key in RESOURCES}
    for row in read_csv(trace):
        key = row['resource']
        if key in intervals:
            intervals[key].extend(windows(row))
    invocations = len(intervals['Session.Invocation'])
    events = {key: merge(v) for key, v in intervals.items()}
    inv = events['Session.Invocation']
    output = events['C2C.HostOutput']
    check(inv and output and events['C2C.HostInput'], f'incomplete trace {trace}')
    ready = max(inv[-1][1], max((b for _, b in events['C2C.StatePageOut']), default=0))
    # The stage runner labels both host extraction and DDR retention HostOutput.
    # Multiple queue and PC records can describe the same physical batch.
    stored = []
    if handoff:
        with handoff.open(encoding='utf-8-sig', newline='') as src:
            stored = merge((int(r['batch_start']), int(r['batch_end']))
                           for r in csv.DictReader(src, delimiter='\t'))
        check(stored and intersect(stored, output) == stored, f'invalid DDR store bounds {handoff}')
        ready = max(ready, stored[-1][1])
    check(output[-1][1] >= ready, 'missing readback')
    ingress = merge(events['C2C.HostInput'] + events['C2C.StatePageIn'])
    loads = events['ICU.ProgramLoad']
    primes = events['ICU.ProgramStart']
    startup = events['ICU.ImemLoadWait']
    check(merge(loads + primes) == startup, f'inconsistent image load timing {trace}')
    weights = merge(events['C2C.E.Prefetch'] + events['C2C.W.Prefetch'])
    outside_weights = duration(weights) - duration(intersect(weights, inv))
    totals = dict(invocations=invocations, ingress=duration(ingress), weights_outside=outside_weights,
                  state_out=duration(events['C2C.StatePageOut']) + duration(stored),
                  page_wait=duration(events['ICU.PageReadyWait']), program_load=duration(loads),
                  program_start=duration(primes), startup=duration(startup),
                  internal_readback=duration(intersect(output, [(0, ready)])) - duration(stored),
                  diagnostic_readback=output[-1][1] - ready)
    usage = measure_trace(trace.parent, ready, trace_name=trace.name,
                          mxms_per_hemisphere=mxms_per_hemisphere)
    full, net = usage['input_to_output_ready'], usage['compute_window']
    check(ingress[0][0] == full['start_cycle'], 'input start mismatch')
    check(net['invocation_cycles'] == duration(inv), 'invocation mismatch')
    totals.update(start=full['start_cycle'], ready=ready, total=full['cycles'],
                  net=net['cycles'], idle_page_wait=net['idle_page_wait_cycles'])
    # Only the idle subset of an explicit page wait is excluded from the net
    # denominator. ProgramLoad and ProgramStart describe the same startup window.
    totals['external_gap'] = totals['total'] - totals['net']
    totals['data_wait'] = totals['ingress'] + outside_weights + totals['state_out'] + totals['idle_page_wait']
    totals['unclassified'] = totals['external_gap'] - totals['data_wait'] - totals['internal_readback']
    check(not totals['unclassified'], f'unattributed or overlapping transfer intervals in {trace}')
    return totals, full, net


def programs(indexes):
    """Validate the active programs and digest their contents in block order."""
    digest = hashlib.sha256()
    active = 0
    for index in indexes:
        active += icu(index, target='ftlpu-lpu32')
        digest.update(index.read_bytes())
        for row in read_csv(index):
            if row['active'] in ('1', 'true'):
                digest.update(sha(index.parent/row['file']).encode())
    return dict(active=active, sha256=digest.hexdigest())


def check_runtime(log, calls, states):
    words = log.split()
    required = {'host_operations': 0, 'state_page_ins': states,
                'state_page_outs': states, 'sxm_architecture': 'mem-buffered',
                'ddr_peak_bytes_per_second': 51200000000, 'lpu_clock_hz': 500000000}
    for key, value in required.items():
        check([word for word in words if word.startswith(key + '=')] ==
              [f'{key}={value}'] * calls, f'missing or inconsistent runtime field {key}')


def chain_evidence(root):
    """One session for Prefill and three contiguous Decode steps."""
    folder = root/'chain'
    ref = json.loads((folder/'summary.json').read_bytes())
    check([s['live'] for s in ref['steps']] == [32, 33, 34, 35] and
          all(s['kv_bit_exact'] and 0 <= s['nrmse'] < .03 for s in ref['steps']),
          'invalid KV chain metrics')
    log = (folder/'run.log').read_text()
    check_runtime(log, 1, 8)
    times, full, net = timeline(folder/'pipeline.csv')
    inputs, outputs, images, indexes = [], {}, [], []
    for step, metrics in enumerate(ref['steps']):
        run = folder/(f'decode{step}' if step else 'prefill')
        if not step:
            inputs.extend(sha(Path(p)) for p in (run/'inputs.txt').read_text().splitlines())
        else:
            inputs.append(sha(run/'token.bin'))
        for name in ('result.0.bin', 'result.state.kv.key.bin', 'result.state.kv.value.bin'):
            outputs[f'{run.name}/{name}'] = sha(run/name)
        images.append(sha(run/'result.runtime.ftlpu'))
        blocks = json.loads((run/'device.ftlpu.resource_plan.json').read_bytes())['native_blocks']
        indexes.extend(run/'icu'/str(i)/'index.csv' for i in range(blocks))
        check(metrics['start'] < metrics['ready'] <= times['ready'], 'bad chain step interval')
    check(len(indexes) == times['invocations'] and f'execution_epochs={len(indexes)}' in log.split(),
          'missing chain block evidence')
    macs = sum(m['macs'] for m in ref['steps'])
    check(0 < macs <= net['mxm_slot_cycles']*1024, 'invalid KV chain MAC count')
    for window in (full, net):
        window['useful_mac'] = macs / (2048*window['cycles'])
    return dict(cycles=times, wall=full, net=net, logical_macs=macs, numeric=ref['steps'],
                folder=str(folder), image=images, inputs=inputs, outputs=outputs, icu=programs(indexes))


def evidence(root, model, phase):
    if model == 'chain':
        return chain_evidence(root)
    recurrence = model in ('recurrence', 'history')
    decode = phase == 'decode'
    if recurrence:
        parent = root/model/'ddr'
        side = 'consumer' if decode else 'producer'
        folder = parent/side
        meta = json.loads((parent/'handoff.json').read_bytes())
        history = model == 'history'
        states = ['history', 'state'] if history else ['state']
        # Bindings are assigned by Tensor. Check the unique physical word count
        # by source output rather than pinning a particular input placement.
        loads = {src: meta['unique_load_words'][dest] for dest, src in meta['edges'].items()}
        check(meta['outputs_identical'] and meta['states'] == states and
              loads == ({1: 256, 2: 192} if history else {1: 256}) and meta['vector_bytes'] == 32,
              f'invalid recurrence state handoff {parent}')
        case = root/model/('t1' if decode else 't32')
        ref = json.loads((case/'summary.json').read_bytes())
        check(ref['dim'] == 32 and ref['tokens'] == (1 if decode else 32)
              and ref['states'] == states, f'unexpected recurrence shape {case}')
        if history:
            graph = json.loads((case/'graph_plan.json').read_bytes())
            check(any(s.get('selected') == 'depthwise_scalar_words' for s in graph['strategy_selections']),
                  'missing scalar word plan')
        outputs = [f'actual.{i}.bin' for i in range(1 + len(states))]
        check(all(sha(folder/f) == sha(case/f) for f in outputs), 'DDR replay differs from reference')
        check_runtime((parent/'stage.log').read_text(), 2, 0)
        trace = folder/'runtime.pipeline.csv'
        store = None if decode else folder/'actual.ddr_store_icu.tsv'
        indexes = [folder/'runtime_icu_programs/index.csv']
        image = folder/'actual.runtime.ftlpu'
        macs = None
        numeric = ref
    else:
        folder = root/model/(phase if model == 'q25' else ('decode1' if decode else 'cache32'))
        ref = json.loads((folder/'summary.json').read_bytes())
        log = (folder/'run.log').read_text()
        check_runtime(log, 1, 2)
        count = int(re.search(r'\bexecution_epochs=(\d+)', log)[1])
        indexes = [folder/'icu'/str(i)/'index.csv' for i in range(count)]
        outputs = ['result.0.bin', 'result.state.kv.key.bin', 'result.state.kv.value.bin']
        if model == 'q25':
            check(ref['status'] == 'passed' and ref['suite'] == phase, 'Qwen2.5 validation missing')
            check_qwen25_native(ref, 1 if decode else 32)
            check(ref['program_sha256'] == sha(folder/'device.ftlpu'), 'Qwen2.5 image mismatch')
            macs = (1 if decode else 32) * (1536*(1536*2+256*2+8960*3)
                                             + 2*12*(33 if decode else 32)*128)
            numeric = dict(hidden=ref['metrics'], kv=ref['state_metrics'])
        else:
            check(ref['kv_bit_exact'] and ref['live'] == (33 if decode else 32), 'Qwen3 KV mismatch')
            macs = ref['macs']
            numeric = {k: ref[k] for k in ('nrmse', 'max_abs', 'kv_bit_exact',
                                          'kv_reference', 'numpy_kv_difference') if k in ref}
        image, trace, store = folder/'result.runtime.ftlpu', folder/'pipeline.csv', None
    times, full, net = timeline(trace, store)
    check(len(indexes) == times['invocations'], f'incomplete native block evidence {folder}')
    for window in (full, net):
        window['useful_mac'] = macs / (2048*window['cycles']) if macs else None
    if macs:
        check(macs <= net['mxm_slot_cycles']*1024, f'MAC count exceeds measured capacity {folder}')
    inputs = [name if name.startswith('@ddr:') else sha(Path(name.split('\t')[0]))
              for name in (folder/'inputs.txt').read_text().splitlines()]
    return dict(cycles=times, wall=full, net=net, logical_macs=macs, numeric=numeric,
                folder=str(folder), image=sha(image), inputs=inputs,
                outputs={f: sha(folder/f) for f in outputs},
                icu=programs(indexes))


def compare(before, after, models):
    result = {}
    for model in models:
        for phase in (('prefill+3decode',) if model == 'chain' else ('prefill', 'decode')):
            label = f'{model}/{phase}'
            a, b = [evidence(root, model, phase) for root in (before, after)]
            for field in ('inputs', 'outputs', 'logical_macs'):
                check(a[field] == b[field], f'{label} {field} differ')
            delta = {k: b['cycles'][k]-v for k, v in a['cycles'].items()}
            result[label] = dict(before=a, after=b, delta=delta, identical_icu_csv=a['icu'] == b['icu'])
            print(label, a['cycles']['total'], b['cycles']['total'], delta['total'],
                  'unclassified', a['cycles']['unclassified'], b['cycles']['unclassified'], flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('before', 'after', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--models', required=True, nargs='+',
                        choices=('q25', 'q3', 'q3full', 'recurrence', 'history', 'chain'))
    args = parser.parse_args()
    results = compare(args.before.resolve(), args.after.resolve(), args.models)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n', encoding='utf8')
