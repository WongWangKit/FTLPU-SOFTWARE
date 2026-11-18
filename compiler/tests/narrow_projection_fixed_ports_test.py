"""A single-token narrow MXM producer must feed both fixed VXM chains."""
import argparse
import json
from pathlib import Path
import numpy as np
from activation_batch_matmul_test import LogicalGraph, bf16, compile_graph, run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('build-dir','target-config','output-dir'):
        p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    graph=LogicalGraph();outputs=[];gold=[]
    x=np.arange(64,dtype='f4').reshape(1,64)/64
    for width in (16,32):
        w=(np.arange(width*64).reshape(width,64)%5-2).astype('i1')
        value=graph.project('projection'+str(width),x,w,1/16)
        offset=np.arange(width,dtype='f4').reshape(1,width)/128
        outputs.append(graph.vector_tiles('gate'+str(width),[(value,'bf16'),(offset,'f32')],
            lambda g:g.add(g.add(0,kind='negate',immediate=0,dtype='f32'),1,kind='add',dtype='f32')))
        gold.append(-bf16(x@w.T.astype('f4')/16)+offset)
    record=dict(status='preparing')
    try:
        exe,env,binary=compile_graph(graph,outputs,out,a.build_dir.resolve(),a.target_config.resolve(),automatic_vector_policy=True)
        run([exe('runtime','compiled_stage_file_runner'),binary,out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        errors=[]
        for i,expected in enumerate(gold):
            actual=np.fromfile(out/f'actual.{i}.bin','<f4').reshape(expected.shape)
            errors.append(int(np.count_nonzero(actual.view('u4')!=expected.view('u4'))))
        record['bit_mismatches']=errors
        assert not any(errors),errors
        record['status']='passed'
    except Exception as e:record.update(status='failed',error=str(e));raise
    finally:(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
