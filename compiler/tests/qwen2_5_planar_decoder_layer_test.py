"""Full seq32 Qwen2.5 decoder and KV outputs through the logical Kernel entry.

Python supplies logical model equations, the existing nonzero-QK W8 fixture and
its unchanged oracle. C++ owns layout, paging, fusion, scheduling and macros.
"""
from device_target import sxm_architecture
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_qkv_norm_test import run, trace_times
from qwen2_5_1_5b_decode_reference_test import make_fixture
from import_hf_decoder_layer import decoder_layer_reference, read_bf16, rope_parameters, rope_theta_value


def prepare(folder):
    x,n0,n1,weights,scales,config,biases=make_fixture(32)
    x=x[:32];seq,hidden=x.shape
    h,kh,d=12,2,128
    inner=weights['gate'].shape[1]
    stages={}
    expected=decoder_layer_reference(x,n0,n1,weights,scales,config,biases,stage_outputs=stages)
    write_dense_graph(folder,x,n0,n1,weights,scales,config,biases,'qwen25_decoder')
    return [expected,stages['key'],stages['value']]


def write_dense_graph(folder,x,n0,n1,weights,scales,config,biases,name):
    """Shared semantic RMSNorm/GQA/SwiGLU layer, without physical decisions."""
    seq,hidden=x.shape
    h=int(config['num_attention_heads']);kh=int(config['num_key_value_heads'])
    d=int(config.get('head_dim',hidden//h));inner=weights['gate'].shape[1]
    _,amplitude,rotary=rope_parameters(config,seq)
    assert amplitude==1 and not config.get('rope_scaling'), 'unsupported semantic RoPE scaling'
    epsilon=f"axis=-1:i64,epsilon={config['rms_norm_eps']:.6e}:f32"
    m=Model(folder)
    m.input('x',x);m.input('norm0',n0);m.input('norm1',n1)
    for role,w in weights.items():m.input(role+'_weight',w,'i8')
    for role,b in biases.items():m.input(role+'_bias',b)
    def op(name,kind,args,shape,attrs=''):
        return m.op(name,kind,args,shape,attrs,generic=True)
    def projection(name,value,k,n):
        return op(name,'matmul',[value,name+'_weight'],(seq,n),
            f'm={seq}:i64,n={n}:i64,k={k}:i64,unit="MXM",rhs_scale={scales[name]:.9e}:f32')
    norm=op('normalized','rms_norm',['x','norm0'],(seq,hidden),epsilon)
    heads={}
    for role,count in [('query',h),('key',kh),('value',kh)]:
        projected=projection(role,norm,hidden,count*d)
        biased=op(role+'_biased','bias_add',[projected,role+'_bias'],(seq,count*d)) if role in biases else projected
        view=m.reshape(role+'_heads',biased,(seq,count,d))
        heads[role]=view if role=='value' else op(role+'_rope','rope',[view],(seq,count,d),
            f'heads={count}:i64,head_dim={d}:i64,theta={rope_theta_value(config):.6e}:f32'+
            (f',rotary_dim={rotary}:i64' if rotary!=d else ''))
    q,k,v=heads['query'],heads['key'],heads['value']
    for name,value in [('key',k),('value',v)]:
        heads[name]=op(name+'_repeat','gqa_broadcast',[value],(seq,h,d),f'query_heads={h}:i64,kv_heads={kh}:i64')
    transposed={name:op(name+'_transpose','transpose',[value],(h,seq,d),'permutation=array<i64:1,0,2>') for name,value in heads.items()}
    scores=op('scores','batch_matmul',[transposed['query'],transposed['key']],(h,seq,seq),'role="qk",transpose_rhs=true')
    prob=op('probability','softmax',[scores],(h,seq,seq),f'axis=-1:i64,causal=true,scale={d**-.5:.9e}:f32')
    pv=op('pv','batch_matmul',[prob,transposed['value']],(h,seq,d),'role="pv",transpose_rhs=false')
    context=op('context_transpose','transpose',[pv],(seq,h,d),'permutation=array<i64:1,0,2>')
    context=m.reshape('context',context,(seq,hidden))
    attention=projection('output',context,hidden,hidden)
    residual=op('residual','elementwise',['x',attention],(seq,hidden),'kind="add"')
    post=op('post_norm','rms_norm',[residual,'norm1'],(seq,hidden),epsilon)
    gate=projection('gate',post,hidden,inner);up=projection('up',post,hidden,inner)
    silu=op('silu','swish',[gate],(seq,inner))
    product=op('product','elementwise',[silu,up],(seq,inner),'kind="multiply"')
    down=projection('down',product,inner,hidden)
    output=op('result','elementwise',[residual,down],(seq,hidden),'kind="add"')
    m.write([output,m.reshape('key_cache',k,(seq,kh*d)),m.reshape('value_cache',v,(seq,kh*d))])
    # The existing dense layer preserves BF16 vector conversion boundaries.
    source=folder/'kernel.mlir'
    source.write_text(source.read_text().replace('ftlpu.vector_bf16_rne_spill=false','ftlpu.vector_bf16_rne_spill=true').replace('@deepseek_swa(', '@'+name+'('))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--compile-only',action='store_true')
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    gold=prepare(out)
    for i,value in enumerate(gold):np.save(out/f'expected.{i}.npy',value)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    record=dict(status='prepared',scope='complete seq32 decoder layer plus new K/V cache, initial cache empty',
        model='Qwen2.5-1.5B',weights='existing synthetic full-shape nonzero-QK W8A16 fixture',
        input_shape=[32,1536],output_shapes=[list(v.shape) for v in gold],
        numeric_limits='unchanged Qwen runner elementwise abs_error <= 0.25 + 0.05 * abs(expected)',
        precision='BF16 activation/output, symmetric INT8 weights, BF16 scales and RoPE coefficients, FP32 arithmetic; fused bias/RoPE product BF16 boundaries retained',
        command=[sys.executable,*sys.argv],target_sha256=sha(a.target_config),host_intermediate_transfers=0)
    def save():(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
    save()
    if a.prepare_only:return
    ext='.exe' if os.name=='nt' else ''
    exe=lambda area,name:a.build_dir.resolve()/area/(name+ext)
    record['executable_sha256']={name:sha(exe(area,name)) for area,name in
        [('compiler','ftlpu-compile'),('runtime','compiled_stage_file_runner')]}
    record['kernel_sha256']=sha(out/'kernel.mlir')
    record['build_dir']=str(a.build_dir.resolve())
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture(a.target_config),FTLPU_GRAPH_PROGRESS='1',FTLPU_SESSION_PROGRESS='1')
    try:
        record['status']='compiling';save()
        run([exe('compiler','ftlpu-compile'),'--input',out/'kernel.mlir','--input-stage','kernel',
            '--target-config',a.target_config.resolve(),'--icu-compression','raw-macro','--mxm-execution','ws',
            '--ffn-schedule','fused','--output',out/'program.ftlpu'],out/'compile.log',env)
        schedule=(out/'decoder_layer.schedule.mlir').read_text()
        assert 'fp16_mxm_distributed_16' not in schedule, 'new path must remain ordinary planar'
        record['ordinary_planar_only']=True
        record['status']='compiled';save()
        if a.compile_only:return
        run([exe('runtime','compiled_stage_file_runner'),out/'program.ftlpu',out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
            '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        metrics=[]
        for i,expected in enumerate(gold):
            actual=read_bf16(out/f'actual.{i}.bin',expected.shape)
            error=np.abs(actual-expected)
            item=dict(output=['hidden','key_cache','value_cache'][i],max_abs=float(error.max()),
                relative_l2=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected)),
                mismatches=int(np.count_nonzero(error>0.25+0.05*np.abs(expected))))
            metrics.append(item)
            assert np.isfinite(actual).all() and item['mismatches']==0,metrics
        record.update(status='passed',metrics=metrics,timing=trace_times(out/'runtime.pipeline.csv'),
            executable_sha256={name:sha(exe(area,name)) for area,name in [('compiler','ftlpu-compile'),('runtime','compiled_stage_file_runner')]},
            program_sha256=sha(out/'program.ftlpu'))
    except Exception as e:record.update(status='failed',error=str(e));raise
    finally:save()


if __name__=='__main__':main()
