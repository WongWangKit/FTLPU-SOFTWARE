"""Run real MoE projections with device-indexed pages and a fixed raw-macro binary per role."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from deepseek_v41_expert_scale_check import lossless_fp8, unpack
from deepseek_v41_routed_expert_test import RESULTS, ROOT, emit_clamped_swiglu, reference_projection
from deepseek_v41_qkv_norm_test import trace_times
from deepseek_v41_swa_test import Model
from import_hf_decoder_layer import read_bf16


def checkpoint(base, catalog, expert, role, rows, columns):
    weights = base/'weights'/f'expert_{expert}'
    if not weights.is_dir():
        weights = RESULTS/'deepseek_v41_flash_layer1_routed_expert_prefill/weights'
    meta = json.loads((weights/'provenance.json').read_text())
    if (meta['expert'], meta['revision'], meta['layer']) != (expert, catalog['revision'], 1):
        raise ValueError('Mismatched checkpoint expert')
    return unpack(weights, meta, role, rows, columns)


def compile_model(directory, role, packed, scales, activations, columns, limit, config, compiler):
    directory.mkdir(exist_ok=True)
    model = Model(directory, False)
    for name, value in activations.items():
        model.input(name, value, 'f32' if name=='route_weight' else 'bf16')
    if role == 'down':
        operand = emit_clamped_swiglu(model, activations['gate'].shape, limit, 'route_weight')
    else:
        operand = 'x'
    model.input('w', packed, 'f8E4M3FN')
    model.input('s', scales, 'f8E8M0FNU')
    model.projection(role, operand, 'w', 's', 1, columns)
    model.write([operand, role] if role=='down' else [role])
    with (directory/'compile.log').open('w') as log:
        subprocess.run([compiler,'--input',directory/'kernel.mlir','--input-stage','kernel',
                        '--target-config',config,'--icu-compression','raw-macro','--mxm-execution','ws',
                        '--output',directory/'program.ftlpu'],stdout=log,stderr=log,check=True)


def down_inputs(base, router, token, slot, seq, width, wait_seconds):
    activations = {}
    deadline = time.monotonic() + wait_seconds
    for role in ('gate','up'):
        upstream = base/f'indexed_{role}_t{token}_n{width}'
        while True:
            try:
                report = json.loads((upstream/'summary.json').read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                report = {}
            if report.get('status') == 'failed':
                raise ValueError(f'Upstream {role} failed: {report.get("error")}')
            if report.get('output_columns') == width and any(
                item['slot'] == slot and item['status'] == 'passed' for item in report.get('slots', [])
            ):
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError(f'Missing verified full-width {role} for slot {slot}')
            time.sleep(min(remaining, 5))
        activations[role] = read_bf16(upstream/f'slot{slot}'/'actual.0.bin', (1,width))
    score = np.fromfile(router/'normalize/actual.0.bin','<f4',count=1,offset=4*(slot*seq+token))
    activations['route_weight'] = score.reshape(1,1)
    return activations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','run'))
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--compiler', type=Path, help='Compiler executable for an isolated build comparison')
    parser.add_argument('--output-dir', type=Path, help='Separate result directory for a comparison run')
    parser.add_argument('--slot', type=int, help='Execute only this routing slot, retaining the full DDR catalog')
    parser.add_argument('--token', type=int, default=4)
    parser.add_argument('--columns', type=int, default=128)
    parser.add_argument('--role', choices=('gate','up','down'), default='gate')
    parser.add_argument('--wait-upstream-seconds', type=int, default=0,
                        help='Time to wait per slot for verified Gate and Up data when testing Down')
    parser.add_argument('--catalog', type=Path, required=True, help='Verified expert-independent checkpoint scales')
    args = parser.parse_args()
    build=args.build.resolve()
    base=RESULTS/'deepseek_v41_flash_layer1_moe_prefill'
    compiler=args.compiler.resolve() if args.compiler else build/'compiler/ftlpu-compile.exe'
    root=args.output_dir.resolve() if args.output_dir else base/f'indexed_{args.role}_t{args.token}_n{args.columns}'
    root.mkdir(parents=True,exist_ok=True)
    router=RESULTS/'deepseek_v41_flash_layer1_router_prefill'
    pre=RESULTS/'deepseek_v41_flash_layer1_pre_moe_prefill'
    route=json.loads((router/'summary.json').read_text())
    assert route['status']=='passed' and 0<=args.token<route['sequence']
    if args.slot is not None and not 0<=args.slot<route['k']:
        parser.error('--slot must be a valid top-k routing position')
    if args.slot is not None and not args.output_dir:
        parser.error('--slot requires a separate --output-dir to preserve the complete run')
    ids=router/'select/ids.u32'
    catalog=json.loads(args.catalog.read_text())
    assert catalog['status']=='passed' and catalog['revision']==route['revision'] and catalog['layer']==1
    weight={'gate':'w1', 'up':'w3', 'down':'w2'}[args.role]
    scale=catalog['projections'][weight]['common_e8m0']
    settings=json.loads((RESULTS/'deepseek_v41_flash_assessment/official_config.json').read_text())['text_config']
    hidden, intermediate = settings['hidden_size'], settings['moe_intermediate_size']
    is_down = args.role == 'down'
    reduction, output_width = (intermediate,hidden) if is_down else (hidden,intermediate)
    if args.columns%32 or not 0<args.columns<=output_width:
        parser.error('--columns must select complete output tiles within the checkpoint matrix')
    if is_down:
        activations={'gate':np.zeros((1,intermediate),'f4'), 'up':np.zeros((1,intermediate),'f4'),
                     'route_weight':np.zeros((1,1),'f4')}
    else:
        activations={'x':read_bf16(pre/'actual.0.bin',(hidden,route['sequence'])).T[args.token:args.token+1].copy()}
    if args.action=='prepare':
        for expert in sorted(catalog['experts']):
            values,scales=checkpoint(base,catalog,expert,weight,output_width,reduction)
            values=values[:args.columns]
            packed,block=lossless_fp8(values,scales[:args.columns],scale)
            out=root/f'expert_{expert}'
            compile_model(out,args.role,packed,block,activations,args.columns,settings['swiglu_limit'],
                          pre/'target_config.json',compiler)
            if not is_down:
                np.save(out/'expected.npy',reference_projection(activations['x'],values))
        (root/'catalog.txt').write_text(str(route['experts'])+'\n'+'\n'.join(map(str,sorted(catalog['experts'])))+'\n')
        return
    # One immutable consumer binary is supplied to all six device-selected slots.
    binary=root/f"expert_{min(catalog['experts'])}"/'program.ftlpu'
    digests={hashlib.sha256((root/f'expert_{e}'/'program.ftlpu').read_bytes()).hexdigest() for e in catalog['experts']}
    if len(digests)!=1: raise ValueError('Compiled projection differs between catalog entries')
    selected_slots=list(range(route['k'])) if args.slot is None else [args.slot]
    record=dict(status='executing',selected_slots=selected_slots,scope='Actual Router ID buffer staged unchanged in DDR; selected slot invocations '
                'use hardware indexed DMA for projection, BF16 inputs, shared E8M0 and FP32 accumulation.',
                projection=args.role,
                revision=catalog['revision'], command=[sys.executable,*sys.argv], input_shape=[1,reduction],
                configuration=str(pre/'target_config.json'), output_columns=args.columns,program_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                catalog_experts=catalog['experts'],precision='E4M3 losslessly recoded from official FP4',slots=[])
    report=root/'summary.json'
    report.write_text(json.dumps(record,indent=2)+'\n')
    try:
        for slot in selected_slots:
            out=root/f'slot{slot}';out.mkdir(exist_ok=True)
            position=args.token*route['k']+slot
            cmd=[build/'runtime/indexed_weight_file_runner.exe',root,ids,str(position),out]
            if is_down:
                # Fixed slot positions select activations from upstream outputs. Only
                # the data-dependent DDR command selects an expert's weight pages.
                slot_input=out/'consumer'
                act=down_inputs(base,router,args.token,slot,route['sequence'],intermediate,args.wait_upstream_seconds)
                common=root/f"expert_{min(catalog['experts'])}"
                packed=np.fromfile(common/'w.bin','u1').reshape(args.columns,reduction)
                block=np.fromfile(common/'s.bin','u1').reshape(args.columns//32,reduction//32)
                compile_model(slot_input,args.role,packed,block,act,args.columns,settings['swiglu_limit'],
                              pre/'target_config.json',compiler)
                if (slot_input/'program.ftlpu').read_bytes()!=binary.read_bytes():
                    raise ValueError('Consumer activation values changed the instruction image')
                cmd.append(slot_input)
            with (out/'run.log').open('w') as log:
                subprocess.run(cmd,stdout=log,stderr=log,check=True)
            subprocess.run([build/'runtime/ftlpu_icu_program_export.exe',out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
                            '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],check=True)
            # The CPU reads the selected ID only for verification after device execution.
            expert=np.fromfile(ids,'<u4',count=1,offset=position*4).item()
            metrics={}
            if is_down:
                weighted=read_bf16(out/'actual.0.bin',(1,intermediate))
                actual=read_bf16(out/'actual.1.bin',(1,args.columns))
                values,_=checkpoint(base,catalog,expert,weight,output_width,reduction)
                np.testing.assert_array_equal(actual,reference_projection(weighted,values[:args.columns]))
                branch=base/'routed'/f'expert_{expert}'
                if not branch.is_dir():
                    branch=RESULTS/'deepseek_v41_flash_layer1_routed_expert_prefill'
                branch_result=json.loads((branch/'multirow_summary.json').read_text())
                assert branch_result['status']=='passed' and branch_result['expert']==expert
                row=branch_result['tokens'].index(args.token)
                with np.load(branch/'reference.npz') as reference:
                    for key, observed in [('weighted',weighted),('down',actual)]:
                        gold=reference[key][row,:observed.size].astype('f8')
                        error=float(np.linalg.norm(observed.ravel()-gold)/np.linalg.norm(gold))
                        if not error<=.003:
                            raise ValueError(f'Slot {slot} {key} exceeded fixed relative L2 limit: {error}')
                        metrics[key+'_relative_l2']=error
                control=read_bf16(branch/'actual.3.bin',(len(branch_result['tokens']),hidden))
                np.testing.assert_array_equal(control[row,:args.columns],actual[0])
            else:
                actual=read_bf16(out/'actual.0.bin',(1,args.columns))
                np.testing.assert_array_equal(actual,np.load(root/f'expert_{expert}'/'expected.npy'))
            with (out/'runtime.pipeline.csv').open(newline='') as f:
                counters={}
                resolved=set()
                indexed_intervals=[]
                prefetch_windows=[]
                for row in csv.DictReader(f):
                    key=row['resource']
                    issues=int(row['inner_count'])*int(row['outer_count'])
                    counters[key]=counters.get(key,0)+issues
                    start,end=int(row['start']),int(row['end'])
                    if key in ('C2C.IndexResolved','C2C.IndexedWeightRead'):
                        indexed_intervals.append((start,end))
                    if key in ('C2C.E.Prefetch','C2C.W.Prefetch'):
                        prefetch_windows.append((start,end))
                    if key=='C2C.IndexResolved':
                        fields=dict(item.split('=',1) for item in row['detail'].split() if '=' in item)
                        resolved.add(int(fields['row']))
            if not counters.get('C2C.IndexResolved') or not any(k.startswith('MXM.') and k.endswith('.Compute') for k in counters):
                raise ValueError('Missing physical index resolution or MXM computation')
            windows=sorted(set(prefetch_windows))
            if any(not any(a<=start and end<=b for a,b in windows) for start,end in indexed_intervals):
                raise ValueError('Indexed DMA event outside the physical C2C prefetch window')
            if resolved!={expert}:
                raise ValueError(f'DMA resolved {resolved}, expected Router expert {expert}')
            if counters.get('C2C.IndexedWeightRead',0)*32 != reduction*args.columns:
                raise ValueError(f"Device did not read the full weight matrix for slot {slot}")
            measured=dict(status='passed', slot=slot, expert=expert, bf16_mismatches=0, **metrics,
                          indexed_weight_bytes=counters['C2C.IndexedWeightRead']*32,
                          index_events=counters['C2C.IndexResolved'], timing=trace_times(out/'runtime.pipeline.csv'))
            (out/'summary.json').write_text(json.dumps(measured,indent=2)+'\n')
            subprocess.run([sys.executable,ROOT/'tools/lpu32_trace_utilization.py',out],check=True)
            measured['utilization']=json.loads((out/'fu_utilization.json').read_text())['compute_window']
            record['slots'].append(measured)
            report.write_text(json.dumps(record,indent=2)+'\n')
        record['status']='passed'
    except Exception as exc:
        record.update(status='failed',error=str(exc))
        raise
    finally:
        report.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    main()
