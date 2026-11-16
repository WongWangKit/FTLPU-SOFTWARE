"""Exercise automatic fixed VXM ports for mixed BF16/FP32 narrow graphs."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from activation_batch_matmul_test import LogicalGraph, bf16, compile_graph, run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    record=dict(status='preparing',scope='32x16 mixed BF16/FP32 pointwise graph, broadcast and sigmoid',
        command=[sys.executable,*sys.argv],input_seed=481617,
        precision='BF16 x; complete FP32 bias, scale, add, multiply and output; native exp/reciprocal LUT',
        limits=dict(arithmetic_rtol=1e-6,arithmetic_atol=1e-7,sigmoid_rtol=1e-3,sigmoid_atol=1e-4))
    try:
        rng=np.random.default_rng(record['input_seed'])
        x=bf16(rng.integers(-16,17,(32,16)).astype('<f4')/16)
        bias=rng.normal(0,.05,(1,16)).astype('<f4')
        bias=(bias.view('<u4') | np.uint32(1)).view('<f4')
        scale=rng.normal(1,.1,(32,16)).astype('<f4')
        scale=(scale.view('<u4') | np.uint32(1)).view('<f4')
        graph=LogicalGraph()
        source='''module {func.func @narrow(%x: tensor<32x16xbf16>,
          %bias: tensor<1x16xf32>, %scale: tensor<32x16xf32>) ->
          (tensor<32x16xf32>,tensor<32x16xf32>,tensor<32x16xf32>) {
          %a = ftlpu.kernel.vector_alu %x, %bias {kind="add", reduce=false,
            use_immediate=false, immediate=0.0:f32} :
            (tensor<32x16xbf16>,tensor<1x16xf32>) -> tensor<32x16xf32>
          %m = ftlpu.kernel.vector_alu %a, %scale {kind="multiply", reduce=false,
            use_immediate=false, immediate=0.0:f32} :
            (tensor<32x16xf32>,tensor<32x16xf32>) -> tensor<32x16xf32>
          %s = ftlpu.kernel.vector_alu %x, %x {kind="sigmoid", reduce=false,
            use_immediate=true, immediate=0.0:f32} :
            (tensor<32x16xbf16>,tensor<32x16xbf16>) -> tensor<32x16xf32>
          return %a, %m, %s : tensor<32x16xf32>,tensor<32x16xf32>,tensor<32x16xf32>
        }}'''
        outputs=graph.run('narrow_pointwise',source,[(x,'bf16'),(bias,'f32'),(scale,'f32')],
            [((32,16),'f32')]*3)
        # No vector precision/chain policy is injected: the C++ graph planner
        # must select the legal fixed-port implementation from the target.
        exe,env,binary=compile_graph(graph,outputs,out,args.build_dir.resolve(),
            args.target_config.resolve(),automatic_vector_policy=True)
        plan=json.loads((out/'graph_plan.json').read_text())
        assert not any('.tokens' in node['name'] for node in plan['nodes'])
        schedule_paths=list(out.glob('*.schedule.mlir'))
        assert len(schedule_paths)==1,schedule_paths
        schedule=schedule_paths[0].read_text()
        queues=[int(x) for x in re.findall(r'ftlpu\.schedule\.vxm[^\n]*?queue = (\d+) :',schedule)]
        assert queues and max(queues)<8,sorted(set(queues))
        record['physical_icu_queues']=sorted(set(queues))
        record['signatures']={name:hashlib.sha256(path.read_bytes()).hexdigest()
            for name,path in dict(target=args.target_config,program=binary,
                compiler=exe('compiler','ftlpu-compile'),runner=exe('runtime','compiled_stage_file_runner')).items()}
        run([exe('runtime','compiled_stage_file_runner'),binary,out/'inputs.txt',out/'actual',
             out/'runtime.pipeline.csv'],out/'execution.log',env)
        expected_add=(x+bias).astype('<f4')
        expected=[expected_add,(expected_add*scale).astype('<f4'),(1/(1+np.exp(-x.astype('f8')))).astype('<f4')]
        errors=[]
        for index,reference in enumerate(expected):
            actual=np.fromfile(out/f'actual.{index}.bin','<f4').reshape(reference.shape)
            rtol=record['limits']['sigmoid_rtol' if index==2 else 'arithmetic_rtol']
            atol=record['limits']['sigmoid_atol' if index==2 else 'arithmetic_atol']
            np.testing.assert_allclose(actual,reference,rtol=rtol,atol=atol)
            errors.append(dict(max_abs=float(np.max(np.abs(actual-reference))),
                nrmse=float(np.linalg.norm(actual-reference)/np.linalg.norm(reference))))
        record.update(status='passed',errors=errors,
            nonzero_low16_bias=int(np.count_nonzero(bias.view('<u4') & np.uint32(0xffff))),
            nonzero_low16_scale=int(np.count_nonzero(scale.view('<u4') & np.uint32(0xffff))))
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
             '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
    except Exception as error:
        record.update(status='failed',error=str(error));raise
    finally:
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True)


if __name__=='__main__':main()
