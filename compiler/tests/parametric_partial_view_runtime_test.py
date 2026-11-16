"""Check partial paired-planar views through the configured real CModel."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from activation_batch_matmul_test import LogicalGraph, bf16, compile_graph, run

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--with-fp32-pack',action='store_true',
        help='Also broadcast the FP32 scalar result through a planar vector consumer')
    parser.add_argument('--with-fp32-transpose',action='store_true',
        help='Also export full-bit FP32 32x32 and 32x64 tile transposes')
    args=parser.parse_args()
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    record=dict(status='preparing',scope='W8A16 projection followed by a partial paired-planar view and FP32 sum of squares',
                selected_rows=[0,7,16,31],selected_columns=[1,35,1,7,34,3,63,32],
                arithmetic='C++ compiler -> raw-macro ICU/FU -> CModel; NumPy reference only',
                input_seed=481336,command=[sys.executable,*sys.argv],
                with_fp32_pack=args.with_fp32_pack,
                with_fp32_transpose=args.with_fp32_transpose,
                target_config=str(args.target_config.resolve()),
                limits=dict(rtol=1e-5,atol=1e-6))
    try:
        rng=np.random.default_rng(481336)
        x=bf16(rng.integers(-8,9,(32,64)).astype('f4')/16)
        weights=rng.integers(-4,5,(64,64),dtype=np.int8)
        graph=LogicalGraph();projected=graph.project('projection',x,weights,1/64)
        view=projected[record['selected_rows'],:][:,record['selected_columns']]
        source='''module {func.func @partial_view_reduce(%x: tensor<4x8xbf16>) -> tensor<4x1xf32> {
          %o = ftlpu.kernel.vector_alu %x, %x {kind="multiply", reduce=true,
              use_immediate=false, immediate=0.0:f32}
            : (tensor<4x8xbf16>,tensor<4x8xbf16>) -> tensor<4x1xf32>
          return %o : tensor<4x1xf32>
        }}'''
        reduced=graph.run('partial_view_reduce',source,[(view,'bf16')],[((4,1),'f32')])[0]
        outputs=[projected,reduced]
        if args.with_fp32_pack:
            broadcast=reduced[:,[0]*64]
            pack_source='''module {func.func @fp32_vector_consumer(%x: tensor<4x64xf32>) -> tensor<4x64xf32> {
              %o = ftlpu.kernel.vector_alu %x, %x {kind="multiply", reduce=false,
                  use_immediate=true, immediate=1.0:f32}
                : (tensor<4x64xf32>,tensor<4x64xf32>) -> tensor<4x64xf32>
              return %o : tensor<4x64xf32>
            }}'''
            outputs.append(graph.run('fp32_vector_consumer',pack_source,
                [(broadcast,'f32')],[((4,64),'f32')])[0])
        transpose_cases=[]
        if args.with_fp32_transpose:
            for shape in ((32,32),(32,64)):
                # An odd low mantissa bit makes BF16-only storage incapable
                # of accidentally passing this opaque four-byte transport.
                values=rng.normal(0,.2,shape).astype('<f4')
                values=(values.view('<u4') | np.uint32(1)).view('<f4')
                assert np.all(values.view('<u4') & np.uint32(0xffff))
                ty=graph.type(shape,'f32')
                source=f'''module {{func.func @fp32_state(%x: {ty}) -> {ty} {{
                  %o = ftlpu.kernel.reshape %x : ({ty}) -> {ty}
                  return %o : {ty}
                }}}}'''
                state=graph.run(f'fp32_state_{shape[0]}x{shape[1]}',source,
                    [(values,'f32')],[(shape,'f32')])[0]
                transpose_cases.append((len(outputs),values))
                outputs.append(state.transpose(1,0))
        exe,env,binary=compile_graph(graph,outputs,out,args.build_dir.resolve(),args.target_config.resolve(),fp32_spills=True)
        record['signatures']={name:hashlib.sha256(path.read_bytes()).hexdigest()
            for name,path in dict(target=args.target_config,program=binary,
                compiler=exe('compiler','ftlpu-compile'),
                runner=exe('runtime','compiled_stage_file_runner')).items()}
        run([exe('runtime','compiled_stage_file_runner'),binary,out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        actual_projection=(np.fromfile(out/'actual.0.bin','<u2').astype('u4')<<16).view('f4').reshape(32,64)
        actual=np.fromfile(out/'actual.1.bin','<f4').reshape(4,1)
        oracle=bf16((x.astype('f8')@(weights.astype('f8')/64).T).astype('f4'))
        np.testing.assert_array_equal(actual_projection,oracle)
        expected=np.sum(actual_projection[record['selected_rows'],:][:,record['selected_columns']].astype('f8')**2,axis=1,keepdims=True).astype('f4')
        np.testing.assert_allclose(actual,expected,**record['limits'])
        if args.with_fp32_pack:
            packed=np.fromfile(out/'actual.2.bin','<f4').reshape(4,64)
            np.testing.assert_array_equal(packed,np.repeat(expected,64,axis=1))
            record['fp32_pack_bit_mismatches']=int(np.count_nonzero(
                packed.view('u4')!=np.repeat(expected,64,axis=1).view('u4')))
            assert record['fp32_pack_bit_mismatches']==0
        if args.with_fp32_transpose:
            record['fp32_transpose']=[]
            for index,values in transpose_cases:
                actual_bits=np.fromfile(out/f'actual.{index}.bin','<u4').reshape(values.T.shape)
                expected_bits=values.T.copy().view('<u4')
                mismatches=int(np.count_nonzero(actual_bits!=expected_bits))
                record['fp32_transpose'].append(dict(input_shape=list(values.shape),
                    output_shape=list(values.T.shape),output_index=index,
                    nonzero_low16_input_values=int(np.count_nonzero(values.view('<u4') & np.uint32(0xffff))),
                    bit_mismatches=mismatches))
                assert mismatches==0,record['fp32_transpose'][-1]
        plan=json.loads((out/'graph_plan.json').read_text())
        allocations=plan.get('transport_buffer_allocations',[])
        record.update(status='passed',actual=actual.tolist(),expected=expected.tolist(),
            transport_buffer_allocations=allocations,max_absolute_error=float(np.max(np.abs(actual-expected))))
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
             '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
    except Exception as error:
        record.update(status='failed',error=str(error));raise
    finally:
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True)

if __name__=='__main__':main()
