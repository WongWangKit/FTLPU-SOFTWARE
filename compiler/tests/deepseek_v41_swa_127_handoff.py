"""Layer-0 post-RoPE SWA. Carry the CModel's actual ring across 127 + 1 + 1 + 1."""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_swa_core_test import reference
from deepseek_v41_attention_input_test import metrics
from deepseek_v41_qkv_norm_test import run, trace_times
from import_hf_decoder_layer import read_bf16

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from lpu32_trace_utilization import measure


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','reference-dir','sink-file','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    q=np.load(a.reference_dir/'q_rope_out.expected.npy').reshape(-1,64,512)[:,:2]
    kv=np.load(a.reference_dir/'kv_rope_out.expected.npy').reshape(-1,512)
    sink=np.fromfile(a.sink_file,'<f4')[:2]
    old=np.zeros((128,512),'f4')
    heads=2
    env={**os.environ,'FTLPU_FILE_RUNNER_MODEL_SESSION':'1','FTLPU_FILE_RUNNER_SXM_ARCHITECTURE':'wide'}
    build=a.build_dir.resolve()
    output=a.output_dir.resolve()
    output.mkdir(parents=True,exist_ok=True)
    report=output/'handoff.json'
    stages=[]
    measured=[]
    previous=None
    for pos in (0,127,128,129):
        t=1 if pos else 127
        d=a.output_dir.resolve()/f'pos{pos}'
        d.mkdir(parents=True,exist_ok=True)
        record=dict(scope='Layer0 post-RoPE SWA, 2/64 query heads, device ring passed between programs',position=pos,tokens=t,status='running')
        report.write_text(json.dumps(dict(status='running',position=pos,passed=stages)))
        (d/'summary.json').write_text(json.dumps(record))
        try:
            m=Model(d,False)
            query=m.input('q',q[pos:pos+t].reshape(1,t,heads,512))
            prior=m.input('prior',old)
            if previous is not None:
                assert (d/'prior.bin').read_bytes()==(previous/'actual.1.bin').read_bytes(), 'ring handoff differs'
            new=m.input('newkv',kv[pos:pos+t])
            ring=m.op('ring','update_rows',[prior,new],(128,512),f'offset={pos%128}:i64',generic=True)
            length=128 if pos else t
            values=m.reshape('values',ring if pos else new,(1,length,1,512))
            attrs=f'scale={512**-.5:.12g}:f32,causal='+('false' if pos else 'true,sliding_window=128:i64')+',query_position=0:i64,attention_sinks=array<f32:'+','.join(f'{v:.9e}' for v in sink)+'>'
            context=m.op('swa','dense_attention',[query,values,values],(1,t,heads,512),attrs)
            m.write([m.reshape('output',context,(t,heads*512)),ring])
            run([build/'compiler/ftlpu-compile.exe','--input',d/'kernel.mlir','--input-stage','kernel','--target-config',a.target_config.resolve(),'--icu-compression','raw-macro','--output',d/'program.ftlpu'],d/'compile.log',env)
            run([build/'runtime/compiled_stage_file_runner.exe',d/'program.ftlpu',d/'inputs.txt',d/'actual',d/'runtime.pipeline.csv'],d/'execution.log',env)
            run([build/'runtime/ftlpu_icu_program_export.exe',d/'actual.runtime.ftlpu',d/'runtime_icu_programs','--pre-execution-dir',d/'actual.pre_execution','--compute-imem-segments'],d/'export.log',env)
            actual=read_bf16(d/'actual.0.bin',(t,heads,512))
            old=read_bf16(d/'actual.1.bin',(128,512))
            end=pos+t
            expected=np.zeros_like(old)
            for i in range(end):
                expected[i%128]=kv[i]
            np.testing.assert_array_equal(old,expected)
            gold=reference(q[:end],kv[:end],sink,window=128)[pos:]
            score=metrics(actual,gold)
            record.update(metrics=score,timing=trace_times(d/'runtime.pipeline.csv'))
            assert score['finite'] and score['relative_l2']<.01 and score['cosine']>.9999,score
            record.update(status='passed',ring_bit_mismatches=0)
            (d/'summary.json').write_text(json.dumps(record,indent=2))
            usage=measure(d)
            (d/'fu_utilization.json').write_text(json.dumps(usage,indent=2))
            measured.append(dict(position=pos,context=score,utilization=usage,
                                 pipeline=str(d/'runtime.pipeline.csv'),icu=str(d/'runtime_icu_programs')))
            stages.append(pos)
            previous=d
        except Exception as exc:
            record.update(status='failed',error=str(exc))
            report.write_text(json.dumps(dict(status='failed',position=pos,passed=stages,error=str(exc))))
            raise
        finally:
            (d/'summary.json').write_text(json.dumps(record,indent=2))
    period=sum(m['utilization']['period_cycles'] for m in measured)
    usage={unit:sum(m['utilization'][unit]*m['utilization']['period_cycles'] for m in measured)/period
           for unit in ('mxm','vxm')}
    report.write_text(json.dumps(dict(status='passed',passed=stages,stages=measured,
                                      period_cycles=period,**usage),indent=2))


if __name__=='__main__':
    main()
