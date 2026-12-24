"""Standalone SWA window validation from real-weight Q/KV references.

This does not claim continuous projection/mHC execution. Python supplies
operator inputs/reference; C++ performs window selection, lowering and execution.
"""
from device_target import sxm_architecture
import argparse,hashlib,json,os,re,sys
from pathlib import Path
import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_swa_core_test import reference
from deepseek_v41_qkv_norm_test import run,trace_times
from deepseek_v41_attention_input_test import metrics
from import_hf_decoder_layer import read_bf16
from deepseek_v41_qkv_reference import REVISION

p=argparse.ArgumentParser(description=__doc__)
for arg in ('build-dir','target-config','reference-dir','sink-file','output-dir'):p.add_argument('--'+arg,type=Path,required=True)
p.add_argument('--heads',type=int,default=2)
a=p.parse_args();d=a.output_dir.resolve();d.mkdir(parents=True,exist_ok=True)
provenance=json.loads((a.sink_file.parent/'provenance.json').read_text())
assert provenance['revision']==REVISION
assert hashlib.sha256(a.sink_file.read_bytes()).hexdigest()==provenance['tensors']['attn_sink']['sha256']
assert json.loads((a.reference_dir/'summary.json').read_text())['revision']==REVISION
q=np.load(a.reference_dir/'q_rope_out.expected.npy').reshape(-1,64,512)[:,:a.heads].copy()
kv=np.load(a.reference_dir/'kv_rope_out.expected.npy');t=len(q)
assert t in (128,160) and len(kv)==t
sinks=np.fromfile(a.sink_file,'<f4')[:a.heads]
gold=reference(q,kv,sinks,window=128);causal=reference(q,kv,sinks)
assert np.array_equal(gold[:128],causal[:128])
if t>128:assert np.max(abs(gold[128:]-causal[128:]))>1e-6
# Window-local scalar-row reference independently checks off-by-one indexing.
for i in (0,127,*((128,159) if t>128 else ())):
    begin=max(0,i-127)
    local=reference(q[i:i+1],kv[begin:i+1],sinks,causal=False)
    np.testing.assert_allclose(gold[i:i+1],local,rtol=1e-12,atol=1e-12)
m=Model(d,False);m.input('q',q.reshape(1,t,a.heads,512));m.input('kv',kv.reshape(1,t,1,512))
y=m.op('swa','dense_attention',['q','kv','kv'],(1,t,a.heads,512),
    f'scale={512**-.5:.9e}:f32,causal=true,query_position=0:i64,sliding_window=128:i64,'+
    'attention_sinks=array<f32:'+','.join(f'{v:.9e}' for v in sinks)+'>')
m.write([m.reshape('output',y,(t,a.heads*512))])
env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture(a.target_config),FTLPU_GRAPH_PROGRESS='1',FTLPU_SESSION_PROGRESS='1')
exe=lambda area,name:a.build_dir.resolve()/area/(name+'.exe')
s=dict(status='preparing',scope='standalone SWA core, real-weight reference-derived inputs; not full attention/mHC',
       sequence=t,heads=a.heads,window=128,limits=dict(relative_l2=.01,cosine=.9999),command=[sys.executable,*sys.argv])
try:
    run([exe('compiler','ftlpu-compile'),'--input',d/'kernel.mlir','--input-stage','kernel','--target-config',a.target_config.resolve(),'--icu-compression','raw-macro','--output',d/'program.ftlpu'],d/'compile.log',env)
    run([exe('runtime','compiled_stage_file_runner'),d/'program.ftlpu',d/'inputs.txt',d/'actual',d/'runtime.pipeline.csv'],d/'execution.log',env)
    run([exe('runtime','ftlpu_icu_program_export'),d/'actual.runtime.ftlpu',d/'runtime_icu_programs','--pre-execution-dir',d/'actual.pre_execution','--compute-imem-segments'],d/'export.log',env)
    actual=read_bf16(d/'actual.0.bin',gold.shape)
    s['metrics']=metrics(actual,gold);s['boundary_metrics']={str(i):metrics(actual[i],gold[i]) for i in (0,127,*((128,159) if t>128 else ()))}
    for r in [s['metrics'],*s['boundary_metrics'].values()]:assert r['finite'] and r['relative_l2']<.01 and r['cosine']>.9999,r
    if t>128:
        s['negative_control_no_window']=metrics(actual[128:],causal[128:])
        assert s['negative_control_no_window']['relative_l2']>.01,'fixture must distinguish omitted window truncation'
    s['timing']=trace_times(d/'runtime.pipeline.csv')
    stats={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',(d/'execution.log').read_text().splitlines()[-1])}
    assert stats['host_operations']==0;s['runtime']=stats;s['status']='passed'
except Exception as e:s.update(status='failed',error=str(e));raise
finally:(d/'summary.json').write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps(s,indent=2))
