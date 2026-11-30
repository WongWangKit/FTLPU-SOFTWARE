"""Validate a complete native packed-FP4 expert with device-resident intermediates."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from deepseek_v41_expert_scale_check import unpack
from deepseek_v41_qkv_reference import REVISION
from deepseek_v41_routed_expert_test import reference_projection, emit_clamped_swiglu
from deepseek_v41_swa_test import Model
from import_hf_decoder_layer import bf16, bf16_bits, read_bf16

ROOT = Path(__file__).resolve().parents[2]


def prepare(out, weights, router, build, smoke=False):
    meta = json.loads((weights/'provenance.json').read_text())
    route = json.loads((router/'summary.json').read_text())
    if not (route['status'] == 'passed' and meta['revision'] == route['revision'] == REVISION
            and meta['layer'] == route['layer'] and not meta.get('shared')):
        raise ValueError('Mismatched checkpoint and router')
    ids = np.fromfile(router/'select/ids.u32','<u4').reshape(route['sequence'],route['k'])
    hits = np.argwhere(ids == meta['expert'])
    if not len(hits):
        raise ValueError('No device-routed token for expert')
    token, slot = map(int,hits[0])
    src = Path(route['input_source'])
    if hashlib.sha256(src.read_bytes()).hexdigest() != route['input_sha256']:
        raise ValueError('MoE hidden does not match router')
    width, half = meta['tensors']['w1.weight']['shape']
    hidden = 2*half
    x = read_bf16(src,(hidden,route['sequence']))[:,token].copy()[None,:]
    checkpoint_width, checkpoint_hidden = width, hidden
    if smoke:
        width,hidden = 64,128
        x = x[:,:hidden].copy()
        cropped = out/'weights'
        cropped.mkdir(exist_ok=True)
        for role in ('w1','w3','w2'):
            orig_n,orig_k = (checkpoint_hidden,checkpoint_width) if role=='w2' else (checkpoint_width,checkpoint_hidden)
            n,k = (hidden,width) if role=='w2' else (width,hidden)
            for field,divisor in [('weight',2),('scale',32)]:
                fn = role+'.'+field+'.bin'
                np.fromfile(weights/fn,'u1').reshape(orig_n,orig_k//divisor)[:n,:k//divisor].tofile(cropped/fn)
    score = np.fromfile(router/'normalize/actual.0.bin','<f4').reshape(route['k'],route['sequence'])[slot,token]
    cfg = json.loads((ROOT/'results/deepseek_v41_flash_assessment/official_config.json').read_text())['text_config']
    limit = float(cfg['swiglu_limit'])
    reference = {}
    for key,role in [('gate','w1'),('up','w3')]:
        matrix,_ = unpack(weights,meta,role,checkpoint_width,checkpoint_hidden)
        reference[key] = reference_projection(x,matrix[:width,:hidden])
    upper = np.minimum(reference['gate'],limit)
    reference['weighted'] = bf16(score * (upper/(1+np.exp(-upper)) * np.clip(reference['up'],-limit,limit)))
    matrix,_ = unpack(weights,meta,'w2',checkpoint_hidden,checkpoint_width)
    reference['down'] = reference_projection(reference['weighted'],matrix[:hidden,:width])
    for key,value in reference.items():
        bf16_bits(value).tofile(out/(key+'.expected.bf16'))
    bf16_bits(x).tofile(out/'x.bf16')
    np.asarray(score,'<f4').tofile(out/'route.f32')
    # The vector compiler consumes only logical types and operations. The
    # integration runner must bind all three values to device-produced SRAM.
    vec = out/'vector'
    vec.mkdir(exist_ok=True)
    model = Model(vec,False)
    model.input('gate',reference['gate'])
    model.input('up',reference['up'])
    model.input('route_weight',np.array([[score]],dtype='f4'),'f32')
    emit_clamped_swiglu(model,(1,width),limit,'route_weight')
    model.write(['weighted'])
    compiler = build/'compiler/ftlpu-compile.exe'
    with (vec/'compile.log').open('w') as log:
        subprocess.run([compiler,'--input',vec/'kernel.mlir','--input-stage','kernel','--icu-compression','raw-macro',
                        '--output',vec/'program.ftlpu'],stdout=log,stderr=log,check=True)
    return dict(revision=REVISION,layer=meta['layer'],expert=meta['expert'],token=token,slot=slot,
                router_sequence=route['sequence'],hidden_source=str(src),hidden_sha256=route['input_sha256'],
                command=[sys.executable,*sys.argv],weight_sha256={key:r['sha256'] for key,r in meta['tensors'].items()},
                hidden=hidden,width=width,smoke=smoke,router_weight=float(score),limit=limit,
                acceptance={'gate_up_mismatches':0,'weighted_relative_l2':0.003,
                            'down_relative_l2':0.003,'down_same_input_mismatches':0})


def run(out, weights, build, evidence):
    plan=json.loads((out/'vector/graph_plan.json').read_text())
    arg={v['logical_argument']:v['binding_index'] for v in plan['input_sources']}
    runner=build/'runtime/packed_fp4_weight_file_runner.exe'
    linker=build/'compiler/ftlpu-link-packed-expert.exe'
    params=[out/'vector/program.ftlpu',str(evidence['hidden']),str(evidence['width']),str(arg[0]),str(arg[1]),out]
    subprocess.run([linker,'emit-command',*params],check=True)
    for stage in ('gate_up','down'):
        with (out/(stage+'.compile.log')).open('w') as log:
            subprocess.run([build/'compiler/ftlpu-compile.exe','--input',out/(stage+'.command.mlir'),
                            '--input-stage','command','--icu-compression','raw-macro','--output',out/(stage+'.ftlpu')],
                           stdout=log,stderr=log,check=True)
    subprocess.run([linker,'link',*params],check=True)
    with (out/'run.log').open('w') as log:
        subprocess.run([runner,'--run-expert',out,out/'weights' if evidence['smoke'] else weights],
                       stdout=log,stderr=log,check=True)


def verify(out, weights, evidence):
    expected_stages = ([f'gate_up_{i}' for i in range(evidence['width']//32)] + ['swiglu_route']
                       + [f'down_{i}' for i in range(evidence['hidden']//64)])
    mxm={f'MXM.{side}0.Compute':{'dot':0,'read':0} for side in 'EW'}
    with (out/'timing.csv').open(newline='') as records, (out/'runtime.pipeline.csv').open('w',newline='') as combined:
        timing=list(csv.DictReader(records))
        if [v['stage'] for v in timing]!=expected_stages:
            raise ValueError('Incomplete expert program')
        for record in timing:
            name=record['stage']
            if name=='swiglu_route':
                continue
            k=evidence['hidden'] if name.startswith('gate_up_') else evidence['width']
            packed_bytes=2*32*(k//2+k//32)
            activation_bytes=4*k if name=='gate_up_0' else 0
            if int(record['ddr_bytes'])!=packed_bytes+activation_bytes:
                raise ValueError(f'Unexpected DDR payload for {name}')
        writer=None
        for record in timing:
            with (out/'trace'/(record['stage']+'.csv')).open(newline='') as stage:
                rows=csv.DictReader(stage)
                if writer is None:
                    writer=csv.DictWriter(combined,rows.fieldnames)
                    writer.writeheader()
                for event in rows:
                    resource=event['resource']
                    if resource in mxm:
                        action=event['detail'].split()[0]
                        field={'Compute':'dot','AccumulatorRead':'read'}[action]
                        count=int(event['inner_count'])*int(event['outer_count'])-int(event['skip_first'])
                        mxm[resource][field]+=count*(int(event['end'])-int(event['start']))
                    writer.writerow(event)
    # Match each captured compute image to its offline result-address relocation.
    linked=out/'linked'
    for name in expected_stages:
        linked_bytes=(linked/(name+'.ftlpu')).read_bytes()
        if linked_bytes!=(out/'images'/(name+'.ftlpu')).read_bytes():
            raise ValueError('Runtime image differs from compiled image: '+name)
    sys.path.insert(0,str(ROOT/'tools'))
    from lpu32_trace_utilization import measure_trace
    begin,end=map(int,(out/'egress.txt').read_text().split())
    metrics=measure_trace(out,begin)
    window=metrics['compute_window']
    if round(window['mxm']*2*window['cycles'])!=sum(v['dot']+v['read'] for v in mxm.values()):
        raise ValueError('MXM issued outside measured computation windows')
    for resource,counts in mxm.items():
        expected_dots=evidence['width']//32*(evidence['hidden']//32+evidence['hidden']//64)
        expected_reads=evidence['width']//32+evidence['hidden']//64
        if counts!={'dot':expected_dots,'read':expected_reads}:
            raise ValueError(f'Incomplete MXM issue trace: {resource} {counts}')
        metrics['active'][resource]=counts['dot']
    dots=sum(v['dot'] for v in mxm.values())
    metrics['accumulator_read_cycles']=sum(v['read'] for v in mxm.values())
    metrics['mxm']=dots/(2*begin)
    window['mxm']=dots/(2*window['cycles'])
    (out/'fu_utilization.json').write_text(json.dumps(metrics,indent=2))
    checks={}
    for label in ('gate','up','weighted','down'):
        n=evidence['hidden'] if label=='down' else evidence['width']
        ref=read_bf16(out/(label+'.expected.bf16'),(1,n))
        actual=read_bf16(out/(label+'.actual.bf16'),(1,n))
        ref64=ref.astype('f8')
        actual64=actual.astype('f8')
        ref_norm=float(np.linalg.norm(ref64))
        ref_bits=np.fromfile(out/(label+'.expected.bf16'),'<u2')
        actual_bits=np.fromfile(out/(label+'.actual.bf16'),'<u2')
        checks[label]={'mismatches':int(np.count_nonzero(ref_bits!=actual_bits)), 'elements':n,
                       'relative_l2':float(np.linalg.norm(actual-ref)/max(ref_norm,1e-30)),
                       'cosine':float(np.clip(np.vdot(actual64,ref64)/max(float(np.linalg.norm(actual64))*ref_norm,1e-30),-1.,1.))}
    meta=json.loads((weights/'provenance.json').read_text())
    width,half=meta['tensors']['w1.weight']['shape']
    mat,_=unpack(weights,meta,'w2',2*half,width)
    same=reference_projection(read_bf16(out/'weighted.actual.bf16',(1,evidence['width'])),
                              mat[:evidence['hidden'],:evidence['width']])
    device_down=np.fromfile(out/'down.actual.bf16','<u2')
    same_mismatches=int(np.count_nonzero(device_down!=bf16_bits(same).ravel()))
    accept=evidence['acceptance']
    passed=(all(checks[k]['mismatches']==0 for k in ('gate','up')) and same_mismatches==0 and
            all(checks[k]['relative_l2']<=accept[k+'_relative_l2'] for k in ('weighted','down')))
    result={**evidence,'status':'passed' if passed else 'failed','checks':checks,
            'down_same_input_mismatches':same_mismatches,'cycles_to_resident_output':begin,
            'output_c2c_cycles':end-begin,'cycles_through_readback':end,'utilization':metrics['compute_window'],
            'ingress_cycles':sum(int(v['dma_end'])-int(v['start']) for v in timing),
            'ingress_bytes':sum(int(v['ddr_bytes']) for v in timing),'device_compute_images':len(timing),
            'verification_command':[sys.executable,*sys.argv]}
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    if not passed:
        raise ValueError('Native FP4 expert failed the pinned numerical acceptance')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('output-dir','build-dir','weights','router'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--smoke',action='store_true',help='Exercise multiple physical pages of a cropped official expert')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--verify-only',action='store_true',help='Recheck existing real device output and traces')
    a=p.parse_args()
    out=a.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if a.verify_only:
        verify(out,a.weights.resolve(),json.loads((out/'fixture.json').read_text()))
    else:
        evidence=prepare(out,a.weights.resolve(),a.router.resolve(),a.build_dir.resolve(),a.smoke)
        (out/'fixture.json').write_text(json.dumps(evidence,indent=2))
        if not a.prepare_only:
            run(out,a.weights.resolve(),a.build_dir.resolve(),evidence)
            verify(out,a.weights.resolve(),evidence)
