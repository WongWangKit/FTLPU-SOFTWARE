"""Official Qwen3.5 full-attention layer and new KV via logical Kernel IR.

Only checkpoint import, semantic equations and independent oracles are Python.
All physical layout, paging and scheduling use the shared C++ compiler.
"""
from device_target import sxm_architecture
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import model_evidence as proof
from qwen3_5_full_attention import load, quantize, dense_layer_source, dense_layer_inputs, reference, bf16
from qwen3_5_full_attention_decoder_layer_test import metrics
from deepseek_v41_qkv_norm_test import run, trace_times


def prepare(out,model,layer,seq):
    x,weights,config,provenance=load(model,layer,seq)
    packed,scales,quantized=quantize(weights,config)
    states={};expected=reference(x,quantized,config,states)
    source=dense_layer_source(seq,config,scales)
    files=[]
    for i,(value,dtype) in enumerate(dense_layer_inputs(x,weights,packed)):
        path=out/f'logical_input{i}.bin'
        ((bf16(value).view('u4')>>16).astype('<u2') if dtype=='bf16' else value.astype('i1')).tofile(path)
        files.append(path.as_posix())
    ty=lambda shape:'tensor<'+'x'.join(map(str,shape))+'xbf16>'
    hidden=ty(x.shape);kv=ty((seq,config['num_key_value_heads']*config['head_dim']))
    heads=ty((seq,config['num_key_value_heads'],config['head_dim']))
    result_types=f'{hidden}, {kv}, {kv}'
    source=source.replace('module {','module attributes {ftlpu.sxm_wide=true,ftlpu.vector_fp32_ingress=true,'
        'ftlpu.vector_bf16_rne_spill=true,ftlpu.common_barrier_protocol=true} {',1)
    source=source.replace(' -> '+hidden+' {',' -> ('+result_types+') attributes {'+
        'ftlpu.logical_inputs='+json.dumps(files)+',ftlpu.artifact_directory='+json.dumps(out.as_posix())+'} {',1)
    source=source.replace(' return %result : '+hidden,
        f' %key_cache = ftlpu.kernel.reshape %key_rope : ({heads}) -> {kv}\n'
        f' %value_cache = ftlpu.kernel.reshape %v_heads : ({heads}) -> {kv}\n'
        f' return %result, %key_cache, %value_cache : {result_types}')
    (out/'kernel.mlir').write_text(source)
    outputs=[expected,states['key_cache'],states['value_cache']]
    for i,value in enumerate(outputs):np.save(out/f'expected.{i}.npy',value)
    return x,outputs,weights,quantized,config,provenance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','model-dir','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--layer',type=int,default=3)
    p.add_argument('--seq-len',type=int,default=32)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--compile-only',action='store_true')
    p.add_argument('--reuse-compiled',action='store_true',help='Reuse only a hash-verified prepared program')
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    proof.require(not any(out.glob('actual.*')) and not (out/'runtime.pipeline.csv').exists(),
                  'use a fresh directory, or reuse a compile-only directory')
    x,gold,weights,quantized,config,provenance=prepare(out,a.model_dir,a.layer,a.seq_len)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    record=dict(status='prepared',model='Qwen/Qwen3.5-0.8B',layer=a.layer,layer_type='full_attention',
        scope='complete seq32 decoder plus new K/V, initial KV empty',synthetic_weights=False,
        checkpoint_provenance=provenance,seq_len=a.seq_len,input_shape=list(x.shape),
        output_shapes=[list(v.shape) for v in gold],includes_ffn=True,qk_norm=True,attention_output_gate=True,
        precision='Existing symmetric per-tensor W8, BF16 activations/scale/gamma/RoPE coefficients, FP32 accumulators',
        pass_limits=dict(reference='same_w8a16_weights FP32 oracle',nrmse=.05,cosine=.999),
        command=[sys.executable,*sys.argv],target_sha256=sha(a.target_config),kernel_sha256=sha(out/'kernel.mlir'))
    save=lambda:(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
    save()
    if a.prepare_only:return
    ext='.exe' if os.name=='nt' else ''
    exe=lambda area,name:a.build_dir.resolve()/area/(name+ext)
    record['executable_sha256']={name:sha(exe(area,name)) for area,name in
        [('compiler','ftlpu-compile'),('runtime','compiled_stage_file_runner')]}
    record['build_dir']=str(a.build_dir.resolve())
    signatures={name:record[name] for name in ('target_sha256','kernel_sha256','executable_sha256')}
    signatures['logical_inputs'] = {p.name:sha(p) for p in out.glob('logical_input*.bin')}
    signatures['exporter'] = sha(exe('runtime','ftlpu_icu_program_export'))
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture(a.target_config),FTLPU_GRAPH_PROGRESS='1',FTLPU_SESSION_PROGRESS='1')
    try:
        record['status']='compiling';save()
        if a.reuse_compiled:
            prepared=json.loads((out/'prepared.json').read_text())
            proof.require(prepared['signatures']==signatures and prepared['program_sha256']==sha(out/'program.ftlpu')
                          and prepared['bindings']==proof.device_bindings(out, sha), 'stale program or inputs')
        else:
            run([exe('compiler','ftlpu-compile'),'--input',out/'kernel.mlir','--input-stage','kernel',
                '--target-config',a.target_config.resolve(),'--icu-compression','raw-macro','--mxm-execution','ws',
                '--ffn-schedule','fused','--output',out/'program.ftlpu'],out/'compile.log',env)
            (out/'prepared.json').write_text(json.dumps(dict(signatures=signatures, bindings=proof.device_bindings(out, sha),
                program_sha256=sha(out/'program.ftlpu')),indent=2))
        proof.require('fp16_mxm_distributed_16' not in (out/'decoder_layer.schedule.mlir').read_text(),
                      'expected planar schedule')
        record.update(status='compiled',ordinary_planar_only=True);save()
        if a.compile_only:return
        run([exe('runtime','compiled_stage_file_runner'),out/'program.ftlpu',out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
            '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        proof.trace(out/'runtime.pipeline.csv')
        proof.icu(out/'runtime_icu_programs/index.csv', target=json.loads(a.target_config.read_bytes())['target']['name'])
        comparisons=[]
        for i,expected in enumerate(gold):
            actual=(np.fromfile(out/f'actual.{i}.bin','<u2').astype('u4')<<16).view('f4').reshape(expected.shape)
            error=metrics(actual,expected);comparisons.append(dict(output=['hidden','key_cache','value_cache'][i],**error))
            record['metrics']=comparisons
            if i==0:record['original_bf16_checkpoint_comparison']=metrics(actual,reference(x,weights,config))
        log=(out/'execution.log').read_text()
        stats={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',[l for l in log.splitlines() if l.startswith('cycles=')][-1])}
        proof.check_device(stats)
        proof.require(stats['outputs'] == 3, 'expected hidden and two KV outputs')
        record.update(execution_stats=stats,timing=trace_times(out/'runtime.pipeline.csv'),program_sha256=sha(out/'program.ftlpu'))
        proof.check_comparisons({e['output']:e for e in comparisons},
                                {'hidden','key_cache','value_cache'}, error='nrmse',
                                limit=.05, cosine=.999, inclusive=True)
        record['status']='passed'
    except Exception as e:record.update(status='failed',error=str(e));raise
    finally:save()


if __name__=='__main__':main()
