"""Official GLM-4-9B layer0 seq32 decoder and new KV via logical Kernel IR.

Python imports the existing canonical official W8 checkpoint and evaluates its
unchanged oracle. C++ chooses all layout, paging, fusion and raw-macro schedules.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from glm4_prefill_fixture import load_inputs
from glm4_decode_test import read, errors
from qwen2_5_planar_decoder_layer_test import write_dense_graph
from import_hf_decoder_layer import decoder_layer_reference
from deepseek_v41_qkv_norm_test import run, trace_times


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(out, checkpoint, imported):
    fixture=load_inputs(checkpoint,imported)
    x=fixture['x'];config=fixture['config'];weights=fixture['weights']
    hidden=x.shape[1];inner=int(config['intermediate_size'])
    for role,shape in [('output',(hidden,hidden)),('gate',(hidden,inner)),
                       ('up',(hidden,inner)),('down',(inner,hidden))]:
        weights[role]=np.fromfile(imported/f'{role}.i8.bin','i1').reshape(shape)
    norm1=read(imported/'post_attention_layernorm.bf16.bin',(hidden,))
    write_dense_graph(out,x,fixture['norm'],norm1,weights,fixture['scales'],config,
                      fixture['biases'],'glm4_decoder')
    stages={}
    expected=decoder_layer_reference(x,fixture['norm'],norm1,weights,fixture['scales'],
                                    config,fixture['biases'],stage_outputs=stages)
    outputs=[expected,stages['key'],stages['value']]
    # Recompute rather than blindly consume saved goldens; bind the importer
    # output to this oracle as well as the original checkpoint provenance.
    for i,(value,name) in enumerate(zip(outputs,('golden','golden.key','golden.value'))):
        assert np.array_equal(value,read(imported/(name+'.bf16.bin'),value.shape)), name
        np.save(out/f'expected.{i}.npy',value)
    return fixture,outputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','checkpoint','imported','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--compile-only',action='store_true')
    p.add_argument('--reuse-compiled',action='store_true')
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    fixture,gold=prepare(out,a.checkpoint.resolve(),a.imported.resolve())
    record=dict(status='prepared',model='zai-org/glm-4-9b',layer=0,layer_type='full_attention',
        scope='complete seq32 decoder with partial RoPE, attention, FFN and new K/V; initial KV empty',
        synthetic_weights=False,checkpoint_provenance=fixture['provenance'],
        imported_metadata=fixture['metadata'],input_shape=[32,4096],output_shapes=[list(x.shape) for x in gold],
        input_source='existing official checkpoint importer input.bf16.bin',
        precision='Existing symmetric per-tensor W8; BF16 activation/bias/scale/RoPE coefficients/output; FP32 accumulation; bias BF16 before partial RoPE',
        pass_limits=dict(reference='unchanged official GLM W8A16 oracle',hidden_relative_l2=.05,
                         new_kv_relative_l2=.03,source='glm4_decode_test.py'),
        imported_file_sha256={p.name:sha(p) for p in a.imported.glob('*') if p.is_file()},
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
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='wide',
               FTLPU_GRAPH_PROGRESS='1',FTLPU_SESSION_PROGRESS='1')
    try:
        record['status']='compiling';save()
        if a.reuse_compiled:
            prepared=json.loads((out/'prepared.json').read_text())
            assert prepared['signatures']==signatures and prepared['program_sha256']==sha(out/'program.ftlpu')
        else:
            run([exe('compiler','ftlpu-compile'),'--input',out/'kernel.mlir','--input-stage','kernel',
                '--target-config',a.target_config.resolve(),'--icu-compression','raw-macro','--mxm-execution','ws',
                '--ffn-schedule','fused','--output',out/'program.ftlpu'],out/'compile.log',env)
            (out/'prepared.json').write_text(json.dumps(dict(signatures=signatures,program_sha256=sha(out/'program.ftlpu')),indent=2))
        assert 'fp16_mxm_distributed_16' not in (out/'decoder_layer.schedule.mlir').read_text()
        record.update(status='compiled',ordinary_planar_only=True);save()
        if a.compile_only:return
        run([exe('runtime','compiled_stage_file_runner'),out/'program.ftlpu',out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
            '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        metrics=[]
        for i,expected in enumerate(gold):
            actual=read(out/f'actual.{i}.bin',expected.shape)
            metrics.append(dict(output=['hidden','key_cache','value_cache'][i],finite=bool(np.isfinite(actual).all()),
                                **errors(actual,expected)))
        log=(out/'execution.log').read_text()
        stats={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',[l for l in log.splitlines() if l.startswith('cycles=')][-1])}
        record.update(metrics=metrics,execution_stats=stats,timing=trace_times(out/'runtime.pipeline.csv'),program_sha256=sha(out/'program.ftlpu'))
        assert stats['host_operations']==0 and stats['outputs']==3
        assert all(e['finite'] and e['relative_l2'] < (.05 if i==0 else .03) for i,e in enumerate(metrics)),metrics
        record['status']='passed'
    except Exception as e:record.update(status='failed',error=str(e));raise
    finally:save()


if __name__=='__main__':main()
