"""One real expert invocation with the routed token and weight from CModel."""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from deepseek_v41_swa_test import Model
from deepseek_v41_qkv_norm_test import run, trace_times
from deepseek_v41_qkv_reference import E4M3FN, REVISION, scales
from import_hf_decoder_layer import bf16, read_bf16


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results'
FP4_VALUES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def unpack(folder, manifest, name, n, k):
    def read(field):
        record = manifest['tensors'][name + '.' + field]
        payload = (folder / record['file']).read_bytes()
        if hashlib.sha256(payload).hexdigest() != record['sha256']:
            raise ValueError(f'{name}.{field} checksum mismatch')
        return np.frombuffer(payload, dtype='u1'), record
    packed, weight = read('weight')
    scale, scale_record = read('scale')
    if (weight['dtype'], weight['shape']) != ('I8', [n, k//2]):
        raise ValueError(f'Unexpected packed E2M1 storage {weight}')
    if (scale_record['dtype'], scale_record['shape']) != ('F8_E8M0', [n, k//32]):
        raise ValueError(f'Unexpected scale format {scale_record}')
    if packed.size != n*k//2 or scale.size != n*k//32:
        raise ValueError(f'Unexpected physical sizes for {weight["name"]}')
    if np.any(scale == 255):
        raise ValueError('Nonfinite E8M0 scale')
    codes = np.empty((n,k), dtype='u1')
    packed = packed.reshape(n,k//2)
    codes[:,::2] = packed & 15
    codes[:,1::2] = packed >> 4
    signed = np.copysign(FP4_VALUES[codes & 7], np.where(codes & 8, -1, 1).astype('f4'))
    scale = scale.reshape(n,k//32)
    values = signed.reshape(n,k//32,32) * scales(scale)[:,:,None]
    return values.reshape(n,k), scale


def lossless_fp8(values, row_scale):
    """Weight import only. Require bit-exact decoding, including signed zero."""
    n,k = values.shape
    # E2M1 tops out at 6, so even the largest row can be shifted up by six bits.
    exponent = row_scale.reshape(n//32,32,k//32).max(axis=1).astype('i2') - 6
    block_scale = np.maximum(exponent, 0).astype('u1')
    factor = scales(block_scale)[:,None,:,None]
    blocks = values.reshape(n//32,32,k//32,32)
    magnitude = np.abs(blocks) / factor
    codes = np.searchsorted(E4M3FN[:127], magnitude).astype('u1')
    codes |= np.signbit(blocks).astype('u1') << 7
    decoded = E4M3FN[codes] * factor
    if not np.array_equal(decoded.view('u4'), blocks.view('u4')):
        raise ValueError('FP8 transport would change a checkpoint weight')
    return codes.reshape(n,k), block_scale


def reference_projection(x, values):
    # Match the specified FP32 K32 partials, starting from the checkpoint FP4.
    n,k = values.shape
    total = np.zeros((len(x),n), dtype='f4')
    for group in range(0,k,32):
        partial = np.zeros_like(total)
        for j in range(group,group+32):
            partial += x[:,j,None] * values[:,j]
        total += partial
    return bf16(total)


def check_device_execution(out):
    stats = dict((k,int(v)) for k,v in re.findall(r'(\w+)=(\d+)',(out/'execution.log').read_text()))
    if stats.get('host_operations') != 0 or stats.get('outputs') != 4:
        raise ValueError('Expected four device outputs and no host computation')
    with (out/'runtime.pipeline.csv').open(newline='') as stream:
        loads = {row['resource'] for row in csv.DictReader(stream)
                 if row['resource'] in ('MXM.E0.Load','MXM.W0.Load') and 'fp8' in row['detail'].lower()}
    if len(loads) != 2:
        raise ValueError('Both MXM hemispheres must issue FP8 weight loads')
    return stats


def emit_clamped_swiglu(model, shape, limit, routing_weight=None):
    def alu(name,kind,lhs,rhs=None,imm=0.,dtype='f32'):
        return model.op(name,'vector_alu',[lhs,rhs or lhs],shape,
                        f'kind="{kind}",use_immediate={str(rhs is None).lower()},immediate={imm:.9e}:f32,reduce=false',dtype)
    for name in ('gate','up'):
        term = alu(name+'_neg','negate',name)
        term = alu(name+'_lower_neg','max',term,imm=-limit)
        term = alu(name+'_upper','negate',term)
        if name=='up':
            alu('up_clamped','max',term,imm=-limit)
    alu('sigmoid','sigmoid','gate_upper')
    alu('silu','multiply','gate_upper','sigmoid')
    if routing_weight is None:
        return alu('swiglu','multiply','silu','up_clamped',dtype='bf16')
    alu('swiglu','multiply','silu','up_clamped')
    return alu('weighted','multiply','swiglu',routing_weight,dtype='bf16')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layer', type=int, choices=(0,1), default=0)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--build', type=Path, default=ROOT/'build-ftlpu-vs2026-direct')
    parser.add_argument('--compiler', type=Path)
    parser.add_argument('--exporter', type=Path, help='ICU exporter built for the executed instruction encoding')
    parser.add_argument('--verify-execution', action='store_true',
                        help='Recheck the saved device outputs, runtime trace and instruction image for the same graph')
    args = parser.parse_args()
    prefix = f'deepseek_v41_flash_layer{args.layer}'
    out = (args.output or RESULTS/(prefix+'_routed_expert_prefill')).resolve()
    previous_graph = (out/'kernel.mlir').read_bytes() if args.verify_execution else None
    directory = out/'weights'
    manifest = json.loads((directory/'provenance.json').read_text())
    router = RESULTS/(prefix+'_router_prefill')
    router_result = json.loads((router/'summary.json').read_text())
    if manifest['revision'] != REVISION or router_result['revision'] != REVISION or router_result['status'] != 'passed':
        raise ValueError('Expected a passing router fixture and weights from the same pinned revision')
    assert router_result.get('layer',0)==args.layer
    for key,entry in manifest['tensors'].items():
        assert entry['name']==f"layers.{args.layer}.ffn.experts.{manifest['expert']}.{key}"
    ids = np.fromfile(router/'select/ids.u32','<u4').reshape(32,6)
    positions = np.argwhere(ids == manifest['expert'])
    if not len(positions) or len(set(positions[:,0])) != len(positions):
        raise ValueError('Expected at least one routed token and unique token IDs per expert')
    token, slot = positions.T
    rows = len(token)
    routing = np.fromfile(router/'normalize/actual.0.bin','<f4').reshape(6,32)[slot,token]
    x = read_bf16(RESULTS/(prefix+'_pre_moe_prefill')/'actual.0.bin',(5120,32)).T[token].copy()
    if rows > 1:
        assigned = np.fromfile(out/'gather/assignments.bin','<u4').reshape(rows,3)
        np.testing.assert_array_equal(assigned[:,:2],positions)
        np.testing.assert_array_equal(assigned[:,2],routing.view('<u4'))
        gathered = read_bf16(out/'gather/rows.bin',(rows,5120))
        np.testing.assert_array_equal(gathered.view('<u4'),x.view('<u4'))
        x = gathered
        routing = assigned[:,2].copy().view('<f4')
    cfg = json.loads((RESULTS/'deepseek_v41_flash_assessment/official_config.json').read_text())['text_config']
    h,f = cfg['hidden_size'],cfg['moe_intermediate_size']
    limit = float(cfg['swiglu_limit'])
    record = dict(status='preparing',layer=args.layer,expert=manifest['expert'],token=token.tolist(),slot=slot.tolist(),route_weight=routing.tolist(),
                  revision=REVISION,transport='lossless FP4/E8M0 to E4M3FN/E8M0; BF16 activation; FP32 accumulation')
    record['scope'] = 'One text routed expert; gathered rows tested independently of shared expert and combine'
    record['acceptance'] = dict(gate_up_bf16_mismatches=0, weighted_and_down_relative_l2=.003)
    report = out/'summary.json'
    report.write_text(json.dumps(record, indent=2))
    model = Model(out, quantize_activation=False)
    model.input('x',x)
    model.input('route_weight',routing.reshape(rows,1).copy(),'f32')
    reference = {}
    def project(name, weight, operand, value, width):
        values, row_scale = unpack(directory,manifest,weight,width,value.shape[1])
        codes, scale = lossless_fp8(values,row_scale)
        model.input(weight,codes,'f8E4M3FN')
        model.input(weight+'_scale',scale,'f8E8M0FNU')
        model.projection(name,operand,weight,weight+'_scale',rows,width)
        reference[name] = reference_projection(value,values)
    project('gate','w1','x',x,f)
    project('up','w3','x',x,f)
    emit_clamped_swiglu(model,(rows,f),limit,'route_weight')
    gate = np.minimum(reference['gate'],limit)
    up = np.clip(reference['up'],-limit,limit)
    reference['weighted'] = bf16(routing[:,None] * (gate/(1+np.exp(-gate))*up))
    record['clipped_elements'] = dict(gate=int(np.count_nonzero(reference['gate']>limit)),
                                      up=int(np.count_nonzero(np.abs(reference['up'])>limit)))
    project('down','w2','weighted',reference['weighted'],h)
    outputs = ['gate','up','weighted','down']
    model.write(outputs)
    if previous_graph is not None and previous_graph != (out/'kernel.mlir').read_bytes():
        raise ValueError('Saved execution belongs to a different logical graph')
    np.savez(out/'reference.npz', **reference)
    build = args.build.resolve()
    target = (RESULTS/(prefix+'_pre_moe_prefill')/'target_config.json' if args.layer else
              RESULTS/'deepseek_v41_flash_layer0_attention_mhc_prefill/target_config.json')
    env = {k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='wide')
    try:
        if not args.verify_execution:
            record['status']='compiling'
            report.write_text(json.dumps(record,indent=2))
            run([args.compiler or build/'compiler/ftlpu-compile.exe','--input',out/'kernel.mlir','--input-stage','kernel',
                 '--target-config',target,'--icu-compression','raw-macro','--mxm-execution','ws',
                 '--output',out/'program.ftlpu'],out/'compile.log',env)
            record['status']='executing'
            report.write_text(json.dumps(record,indent=2))
            run([build/'runtime/compiled_stage_file_runner.exe',out/'program.ftlpu',out/'inputs.txt',out/'actual',
                 out/'runtime.pipeline.csv'],out/'execution.log',env)
        run([args.exporter or build/'runtime/ftlpu_icu_program_export.exe',out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
             '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        record['timing']=trace_times(out/'runtime.pipeline.csv')
        record['runtime']=check_device_execution(out)
        record['metrics']={}
        for index,name in enumerate(outputs):
            gold = reference[name]
            observed = read_bf16(out/f'actual.{index}.bin',gold.shape)
            delta = observed.astype('f8') - gold
            metric = dict(relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(gold)),
                          max_abs=float(np.max(np.abs(delta))),unequal=int(np.count_nonzero(delta)))
            record['metrics'][name]=metric
        passed = all(record['metrics'][name]['unequal']==0 for name in ('gate','up'))
        passed &= all(record['metrics'][name]['relative_l2'] <= .003 for name in ('weighted','down'))
        weighted_device = read_bf16(out/'actual.2.bin',(rows,f))
        down_device = read_bf16(out/'actual.3.bin',(rows,h))
        down_local = reference_projection(weighted_device,unpack(directory,manifest,'w2',h,f)[0])
        record['down_bf16_mismatches_on_device_intermediate'] = int(np.count_nonzero(down_local!=down_device))
        passed &= record['down_bf16_mismatches_on_device_intermediate']==0
        record['program_sha256'] = hashlib.sha256((out/'program.ftlpu').read_bytes()).hexdigest()
        if not passed:
            raise ValueError(f'Expert numerical comparison failed: {record["metrics"]}')
        record['status']='passed'
    except Exception as error:
        record.update(status='failed',error=str(error))
        raise
    finally:
        report.write_text(json.dumps(record,indent=2))


if __name__ == '__main__':
    main()
