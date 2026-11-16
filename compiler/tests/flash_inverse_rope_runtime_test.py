"""Native Flash context -> inverse RoPE -> optional grouped projection."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_qkv_norm_test import run, trace_times
from deepseek_v41_attention_input_test import metrics, check_icu_export
from deepseek_v41_native_rope_test import validate_rotary_pipeline
from dense_attention_core_test import reference
from import_hf_decoder_layer import bf16, bf16_bits, read_bf16
from deepseek_v41_qkv_reference import project_grouped_bf16_activation


def inverse_reference(value):
    # Independent complex FP64 reference; only final stores round to BF16.
    angle=np.arange(32,dtype='f8')[:,None,None]*10000**(-np.arange(0,64,2,dtype='f8')/64)[None,None,:]
    tail=value[...,448:].astype('f8')
    rotated=(tail[...,::2]+1j*tail[...,1::2])*np.exp(-1j*angle)
    result=value.copy()
    result[...,448::2]=bf16(rotated.real.astype('f4'))
    result[...,449::2]=bf16(rotated.imag.astype('f4'))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--heads',type=int,default=16)
    parser.add_argument('--projection-groups',type=int,default=0)
    parser.add_argument('--projection-width',type=int,default=128,help='Output columns per group')
    args=parser.parse_args()
    folder=args.output_dir.resolve();folder.mkdir(parents=True,exist_ok=True)
    heads=args.heads
    rng=np.random.default_rng(4133)
    q=bf16(rng.normal(0,.3,(1,32,heads,512)).astype('f4'))
    k=bf16(rng.normal(0,.3,(1,32,2,512)).astype('f4'))
    v=bf16(rng.normal(0,.4,k.shape).astype('f4')+np.arange(32,dtype='f4')[None,:,None,None]/8)
    model=Model(folder,quantize_activation=False)
    for name,data in [('q',q),('k',k),('v',v)]:model.input(name,data)
    context=model.op('attention','dense_attention',['q','k','v'],q.shape,
        f'scale={512**-.5:.9e}:f32,causal=true,query_position=0:i64')
    inverse=model.rotary('inverse_rope',model.reshape('heads',context,(32,heads,512)),heads,True)
    outputs=[model.reshape('context_output',context,(32,heads*512)),
             model.reshape('inverse_output',inverse,(32,heads*512))]
    if args.projection_groups:
        groups=args.projection_groups;n=args.projection_width;projection_k=heads*512//groups
        assert heads%groups==0 and n%64==0
        # Varied finite FP8 values, independent per-block power-of-two scales.
        w=rng.integers(16,88,(groups*n,projection_k),dtype='u1')
        w|=(rng.integers(0,2,w.shape,dtype='u1')<<7)
        ws=rng.integers(120,125,(groups*n//32,projection_k//32),dtype='u1')
        model.input('weight',w,'f8E4M3FN');model.input('weight_scale',ws,'f8E8M0FNU')
        outputs.append(model.projection('projection',outputs[1],'weight','weight_scale',32,groups*n,groups=groups))
    model.write(outputs,rope_tile_overlap=True)
    ext='.exe' if os.name=='nt' else ''
    exe=lambda area,name:args.build_dir.resolve()/area/(name+ext)
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='wide',FTLPU_GRAPH_PROGRESS='1')
    record=dict(status='running',shape=list(q.shape),precision='BF16 storage, FP32 arithmetic, RNE output',raw_macro=True)
    if args.projection_groups:
        record['projection']=dict(groups=groups,per_group_k=projection_k,per_group_n=n,
            weights='E4M3FN with E8M0 block32 scales; BF16 dequantization at MXM',
            input_shape=[32,heads*512],output_shape=[32,groups*n])
    try:
        run([exe('compiler','ftlpu-compile'),'--input',folder/'kernel.mlir','--input-stage','kernel',
             '--target-config',args.target_config.resolve(),'--icu-compression','raw-macro',
             '--output',folder/'program.ftlpu'],folder/'compile.log',env)
        plan=json.loads((folder/'graph_plan.json').read_text())
        record['pipeline_structure']=validate_rotary_pipeline(plan,True)
        assert plan['native_output_archive_copies']==0
        assert not any(c['reason']=='graph_result_export' or c['phase'].startswith('inverse_rope')
                       for c in plan['linker_mem_transports'])
        assert 'distributed_16' not in (folder/'decoder_layer.schedule.mlir').read_text()
        if args.projection_groups:
            accesses=[p for node in plan['nodes'] if node['name'].startswith('projection.')
                      for p in node.get('access_plans',[]) if p.get('strategy')=='projection_native_addresses']
            assert accesses and sum(p['copied_vectors'] for p in accesses)==heads*512
            copies=[c for c in plan['linker_mem_transports'] if c['phase'].startswith('projection.')]
            assert all(c['reason']=='projection_remote_replication' for c in copies)
            assert sum(c['vectors'] for c in copies)==heads*512
            record['native_projection_inputs']=accesses
        run([exe('runtime','compiled_stage_file_runner'),folder/'program.ftlpu',folder/'inputs.txt',
             folder/'actual',folder/'runtime.pipeline.csv'],folder/'execution.log',env)
        run([exe('runtime','ftlpu_icu_program_export'),folder/'actual.runtime.ftlpu',folder/'runtime_icu_programs',
             '--pre-execution-dir',folder/'actual.pre_execution','--compute-imem-segments'],folder/'export.log',env)
        record['icu_export_validation']=check_icu_export(folder/'runtime_icu_programs')
        actual=read_bf16(folder/'actual.0.bin',(32,heads,512))
        rotated=read_bf16(folder/'actual.1.bin',actual.shape)
        local=inverse_reference(actual)
        gold=reference(q,k,v,512**-.5,True,0).reshape(actual.shape)
        record.update(context=metrics(actual,gold),inverse_local=metrics(rotated,local),
            inverse_global=metrics(rotated,inverse_reference(gold)),
            prefix_bit_mismatches=int(np.count_nonzero(bf16_bits(actual[...,:448])!=bf16_bits(rotated[...,:448]))),
            token0_bit_mismatches=int(np.count_nonzero(bf16_bits(actual[0])!=bf16_bits(rotated[0]))),
            timing=trace_times(folder/'runtime.pipeline.csv'))
        assert record['context']['relative_l2']<.01 and record['inverse_global']['relative_l2']<.01
        assert record['inverse_local']['relative_l2']<.001
        assert record['prefix_bit_mismatches']==record['token0_bit_mismatches']==0
        if args.projection_groups:
            projected=read_bf16(folder/'actual.2.bin',(32,groups*n))
            gold=project_grouped_bf16_activation(rotated.reshape(32,heads*512),w,ws,groups)
            mismatches=int(np.count_nonzero(bf16_bits(projected)!=bf16_bits(gold)))
            record['projection_local']=dict(**metrics(projected,gold),bf16_bit_mismatches=mismatches)
            assert mismatches==0,record['projection_local']
        record['status']='passed'
    except Exception as exc:
        record.update(status='failed',error=str(exc));raise
    finally:
        (folder/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k!='icu_export_validation'}))


if __name__=='__main__':main()
