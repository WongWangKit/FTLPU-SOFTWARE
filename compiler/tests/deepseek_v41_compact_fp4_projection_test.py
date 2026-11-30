"""Run a compact DDR expert page through SXM and the native packed MXM ports."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))

from deepseek_v41_expert_scale_check import unpack
from deepseek_v41_qkv_norm_test import run, trace_times
from deepseek_v41_qkv_reference import REVISION
from import_hf_decoder_layer import bf16, bf16_bits, read_bf16


def down_input_fixture(weights, manifest, router, route, token, slot, hidden):
    """Independent W2 input in model precision, starting from the device-routed hidden."""
    from deepseek_v41_routed_expert_test import reference_projection
    width, half_k = manifest['tensors']['w1.weight']['shape']
    inputs = []
    for name in ('w1', 'w3'):
        matrix, _ = unpack(weights, manifest, name, width, 2*half_k)
        inputs.append(reference_projection(hidden[None, :], matrix)[0])
    params = Path(__file__).resolve().parents[2]/'results/deepseek_v41_flash_assessment/official_config.json'
    limit = float(json.loads(params.read_text())['text_config']['swiglu_limit'])
    gate = np.minimum(inputs[0], limit)
    up = np.clip(inputs[1], -limit, limit)
    routed = np.fromfile(router/'normalize/actual.0.bin','<f4').reshape(route['k'], route['sequence'])
    weight = routed[slot, token]
    return bf16(weight * (gate/(1 + np.exp(-gate)) * up)), float(weight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('weights', 'router', 'compiler', 'build-dir', 'output-dir'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--projection', choices=['w1', 'w3', 'w2'], required=True)
    parser.add_argument('--first-column', type=int, default=0)
    parser.add_argument('--k', type=int, help='Optional reduction prefix in multiples of 32')
    parser.add_argument('--kernel', action='store_true', help='Compile logical Kernel IR and use the standard file runner and ModelSession')
    parser.add_argument('--bf16-output', action='store_true', help='Exercise the native BF16 result port with Kernel IR')
    args = parser.parse_args()
    if args.bf16_output and not args.kernel:
        parser.error('--bf16-output requires --kernel')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.weights/'provenance.json').read_text())
    route = json.loads((args.router/'summary.json').read_text())
    if not (route['revision'] == meta['revision'] == REVISION and route['status'] == 'passed'
            and route['layer'] == meta['layer'] and not meta.get('shared')):
        raise ValueError('Router and routed expert must belong to the same verified revision and layer')
    weight = meta['tensors'][args.projection+'.weight']
    scale = meta['tensors'][args.projection+'.scale']
    n, half = weight['shape']
    full_k = 2*half
    k = args.k if args.k is not None else full_k
    first = args.first_column
    if not (0 < k <= full_k and k % 32 == 0 and first % 32 == 0 and 0 <= first <= n-32):
        parser.error('The requested projection must contain aligned K32 groups and 32 output channels')
    w, _ = unpack(args.weights, meta, args.projection, n, full_k)
    ids = np.fromfile(args.router/'select/ids.u32','<u4').reshape(route['sequence'],route['k'])
    tokens, slots = np.nonzero(ids == meta['expert'])
    if not len(tokens):
        raise ValueError('The device route did not select this expert')
    token, slot = int(tokens[0]), int(slots[0])
    source = Path(route['input_source'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != route['input_sha256']:
        raise ValueError('The activation changed after routing')
    hidden_size = meta['tensors']['w1.weight']['shape'][1]*2
    hidden = read_bf16(source, (hidden_size, route['sequence']))[:, token].copy()
    x = hidden
    input_kind = 'Device MoE hidden for the routed token'
    routing_weight = None
    if args.projection == 'w2':
        x, routing_weight = down_input_fixture(args.weights, meta, args.router, route, token, slot, hidden)
        input_kind = 'Independent BF16 weighted SwiGLU reference fixture from checkpoint W1/W3, device hidden and device router weight'
    if len(x) != full_k:
        raise ValueError('Expert projection input width does not match the checkpoint')
    x = x[:k].copy()
    act = out/'activation.bf16'
    bf16_bits(x).tofile(act)
    expected = np.zeros(32,'f4')
    for g in range(0,k,32):
        partial = np.zeros(32,'f4')
        for i in range(g,g+32):
            partial += x[i]*w[first:first+32,i]
        expected += partial
    runner = args.build_dir.resolve()/'runtime/packed_fp4_weight_file_runner.exe'
    exporter = runner.with_name('ftlpu_icu_program_export.exe')
    command = out/'weight.command.mlir'
    program = out/'program.ftlpu'
    steps = {
        'lower': [runner, '--emit-compact', command, k//32],
        'compile': [args.compiler.resolve(),'--input',command,'--input-stage','command',
                    '--icu-compression','raw-macro','--output',program],
        'execute': [runner,'--compact',args.weights/weight['file'],args.weights/scale['file'],
                    full_k,act,first,out,program],
        'export': [exporter,program,out/'runtime_icu_programs','--pre-execution-dir',out/'actual.pre_execution'],
    }
    if args.kernel:
        x_type=f'tensor<1x{k}xbf16>'
        w_type=f'tensor<32x{k//2}xi8>'
        s_type=f'tensor<32x{k//32}xf8E8M0FNU>'
        y_type='tensor<1x32x'+('bf16' if args.bf16_output else 'f32')+'>'
        types=f'({x_type},{w_type},{s_type}) -> {y_type}'
        command=out/'kernel.mlir'
        command.write_text(f'module {{func.func @projection(%x:{x_type},%w:{w_type},%s:{s_type}) -> {y_type} {{\n'
                           f' %y = ftlpu.kernel.packed_fp4_projection %x, %w, %s : {types}\n'
                           f' return %y : {y_type}\n}}}}\n')
        logical=[]
        for entry,depth,stride in [(weight,k//2,full_k//2),(scale,k//32,full_k//32)]:
            # Slice only logical output rows and reduction extent. The runtime
            # binding layout, produced by the compiler, owns all DDR plane packing.
            file=out/entry['file']
            np.fromfile(args.weights/entry['file'],'u1').reshape(n,stride)[first:first+32,:depth].tofile(file)
            logical.append(file)
        manifest=out/'inputs.txt'
        manifest.write_text('\n'.join(map(str,[act,*logical]))+'\n')
        steps={
            'compile':[args.compiler.resolve(),'--input',command,'--input-stage','kernel','--mxm-execution','ws',
                       '--icu-compression','raw-macro','--output',program],
            'execute':[runner.with_name('compiled_stage_file_runner.exe'),program,manifest,out/'actual',out/'runtime.pipeline.csv'],
            'export':[exporter,out/'actual.runtime.ftlpu',out/'runtime_icu_programs','--pre-execution-dir',
                      out/'actual.pre_execution','--compute-imem-segments'],
        }
    report = out/'summary.json'
    record = dict(status='running',revision=REVISION,layer=meta['layer'],expert=meta['expert'],
                  projection=args.projection,token=token,first_column=first,tested_shape=[32,k],
                  source_shape=[n,full_k],hidden_source=str(source),hidden_sha256=route['input_sha256'],
                  activation_source=input_kind,activation_sha256=hashlib.sha256(act.read_bytes()).hexdigest(),
                  slot=slot,routing_weight=routing_weight,
                  weight_sha256=weight['sha256'],scale_sha256=scale['sha256'],
                  scope='One N32 page, compact DDR payload, device SXM scale fan-out, K32 FP32 accumulation. Accumulator is read diagnostically.',
                  command=[sys.executable,*sys.argv],steps={name:list(map(str,args)) for name,args in steps.items()})
    report.write_text(json.dumps(record,indent=2))
    try:
        for name, arguments in steps.items():
            env={**os.environ,'FTLPU_FILE_RUNNER_MODEL_SESSION':'1','FTLPU_SESSION_BENCHMARK':'1'} if args.kernel else None
            run(arguments,out/(name+'.log'),env)
        if args.kernel:
            if args.bf16_output:
                actual=np.fromfile(out/'actual.0.bin','<u2')
                reference=bf16_bits(expected)
                np.testing.assert_array_equal(actual,reference)
            else:
                actual=np.fromfile(out/'actual.0.bin','<f4')
                reference=expected
                np.testing.assert_array_equal(actual.view('u4'),reference.view('u4'))
            timing=trace_times(out/'runtime.pipeline.csv')
            record.update(timing=timing,compiler_entry='kernel',output_dtype='bf16' if args.bf16_output else 'f32',
                          output_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
                          reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                          scope='Logical packed FP4 projection, one N32 output page. ModelSession runs C2C ingress, SXM, MXM and output readback.')
            ingress=timing['initial_ingress_cycles']
            execution=timing['invocation_cycles']
            from lpu32_trace_utilization import measure_trace
            measured=measure_trace(out,timing['cold_cycles_through_compute'])
            benchmark = next(line for line in (out/'execute.log').read_text().splitlines()
                             if line.startswith('Session benchmark:'))
            counters = {key:int(value) for key,value in re.findall(r'(\w+)=(\d+)',benchmark)}
            assert counters['physical_cycles'] == execution
            net = counters['logical_cycles']
            record['session_counters'] = counters
        else:
            actual = np.fromfile(out/'accumulator.f32','<f4')
            np.testing.assert_array_equal(actual.view('u4'),expected.view('u4'))
            ingress,execution,net,payload = map(int,(out/'cycles.txt').read_text().split())
        with (out/'runtime.pipeline.csv').open(newline='') as f:
            events = list(csv.DictReader(f))
        def issues(row):
            return (int(row['end'])-int(row['start'])) * (
                int(row['inner_count'])*int(row['outer_count'])-int(row['skip_first']))
        def count(resource, detail=''):
            return sum(issues(e) for e in events if e['resource']==resource and detail in e['detail'])
        groups = k//32
        if args.kernel:
            payload = 0
            for event in events:
                if event['resource'] != 'C2C.E.DMA' or int(event['start']) >= ingress:
                    continue
                vectors = int(next(word[8:] for word in event['detail'].split() if word.startswith('vectors=')))
                for outer in range(int(event['outer_count'])):
                    base = int(event['start']) + outer * int(event['outer_interval'])
                    for inner in range(int(outer == 0 and int(event['skip_first'])), int(event['inner_count'])):
                        cycle = base + inner * int(event['inner_interval'])
                        if cycle < ingress:
                            payload += 32 * vectors * min(int(event['end']) - int(event['start']), ingress - cycle)
        assert payload == 32*k//2 + 32*groups + 2*k
        assert count('MXM.E0.Compute', 'Compute dataflow=ws') == groups
        for marker in ('param_ue8m0','packed_fp4_e2m1'):
            assert count('MXM.E0.Load',marker)==groups*32
        assert any(e['resource'].startswith('SXM.') for e in events)
        assert any('WriteSync' in e['resource'] for e in events)
        assert not any(e['resource'].startswith('VXM.') for e in events)
        cold = ingress+execution
        last = max(int(e['end'])+(int(e['inner_count'])-1)*int(e['inner_interval'])+
                   (int(e['outer_count'])-1)*int(e['outer_interval']) for e in events)
        if args.kernel:
            assert last==timing['trace_end_exclusive'] and last>=cold
        else:
            assert 0 <= cold-last < 32
        assert 0 < net <= execution
        with (out/'runtime_icu_programs/index.csv').open(newline='') as f:
            active = [e for e in csv.DictReader(f) if int(e['active'])]
        phases = set()
        for queue in active:
            with (out/'runtime_icu_programs'/queue['file']).open(newline='') as f:
                for item in csv.DictReader(line for line in f if not line.startswith('#')):
                    phases.add(item['phase'])
        assert 'execution' in phases and any(p.startswith('pre_execution') for p in phases), phases
        util = measured if args.kernel else dict(period_cycles=cold,mxm=groups/(2*cold),vxm=0,
                    compute_window=dict(cycles=net,mxm=groups/(2*net),vxm=0))
        if args.kernel:
            # All operands arrive before launch. The ICU logical clock advances
            # only after instruction loading has finished and execution is enabled.
            acc_reads = count('MXM.E0.Compute', 'AccumulatorRead')
            assert acc_reads == 1 and measured['active']['MXM.E0.Compute'] == groups + acc_reads
            util['active']['MXM.E0.Compute'] = groups
            util['accumulator_read_cycles'] = acc_reads
            util['mxm'] = groups/(2*cold)
            util['compute_window'] = dict(cycles=net, mxm=groups/(2*net), vxm=0,
                                          invocation_cycles=execution, outside_invocation_cycles=ingress)
        (out/'fu_utilization.json').write_text(json.dumps(util,indent=2))
        record.update(status='passed',checked_outputs=32,output_mismatches=0,
                      ingress_cycles=ingress,execution_cycles=execution,compute_cycles=net,
                      weight_bytes=16*32*groups,scale_bytes=32*groups,activation_bytes=2*k,
                      c2c_bytes=payload,utilization=util,raw_macro_sha256=hashlib.sha256(program.read_bytes()).hexdigest())
        if not args.bf16_output:
            record['fp32_mismatches']=0
    except Exception as exc:
        record.update(status='failed',error=str(exc))
        raise
    finally:
        report.write_text(json.dumps(record,indent=2))


if __name__ == '__main__':
    main()
