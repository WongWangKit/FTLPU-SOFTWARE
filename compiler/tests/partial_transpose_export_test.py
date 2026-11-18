"""Bit-exact partial SXM transpose exports, including a single decode lane."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from activation_batch_matmul_test import LogicalGraph, bf16, compile_graph, run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    graph=LogicalGraph();outputs=[];expected=[];rng=np.random.default_rng(871117)
    for dtype in ('bf16','f32'):
        values=rng.normal(0,.5,(64,32)).astype('<f4')
        if dtype=='bf16':values=bf16(values)
        else:values=(values.view('<u4')|np.uint32(1)).view('<f4')
        ty=graph.type(values.shape,dtype)
        source=f'''module {{func.func @input(%x:{ty})->{ty} {{
          %r=ftlpu.kernel.reshape %x : ({ty})->{ty}
          return %r:{ty}
        }}}}'''
        value=graph.run('input_'+dtype,source,[(values,dtype)],[(values.shape,dtype)])[0]
        for live in (1,7,32):
            outputs.append(value.transpose(1,0)[:live,:])
            bits=values.T[:live].copy().view('<u4')
            if dtype=='bf16':bits=(bits>>16).astype('<u2')
            expected.append((dtype,live,bits))
    record=dict(status='preparing',scope='opaque BF16/FP32 partial transpose export',
                target_sha256=hashlib.sha256(a.target_config.read_bytes()).hexdigest())
    try:
        exe,env,binary=compile_graph(graph,outputs,out,a.build_dir.resolve(),a.target_config.resolve(),fp32_spills=True)
        run([exe('runtime','compiled_stage_file_runner'),binary,out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        record['cases']=[]
        for i,(dtype,live,bits) in enumerate(expected):
            actual=np.fromfile(out/f'actual.{i}.bin',bits.dtype).reshape(bits.shape)
            errors=int(np.count_nonzero(actual!=bits))
            record['cases'].append(dict(dtype=dtype,live_rows=live,bit_mismatches=errors))
            assert errors==0,record['cases'][-1]
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
             '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        record['status']='passed'
    except Exception as e:record.update(status='failed',error=str(e));raise
    finally:(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
