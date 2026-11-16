"""Official-weight Qwen3.5 readout RMSNorm and output-gate numerical diagnostic.

Python supplies a reference readout and z as BF16 fixtures. All normalization,
gating, layout, and instruction generation execute in the C++ compiler/CModel.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from activation_batch_matmul_test import LogicalGraph, bf16, compile_graph, run
from qwen3_5_resident_decoder_layer_test import load_imported_layer, linear_decoder_layer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir','target-config','package','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--with-post-layer',action='store_true',
        help='Also execute official z/out projections, residuals, post norm, and fused FFN')
    args=parser.parse_args()
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    limit=.03 if args.with_post_layer else .012
    record=dict(status='preparing',scope='official-weight readout RMSNorm + SiLU output gate, seq32',
                pass_limits=dict(nrmse=limit,cosine=.999),
                precision='BF16 input readout/z/gamma and output, existing FP32 VXM arithmetic')
    try:
        x,weights,packed,scales,config=load_imported_layer(args.package.resolve())
        stages={};linear_decoder_layer(x,weights,config,stages=stages)
        core=bf16(stages['delta_core']).reshape(x.shape[0],config.value_width)
        z=bf16(stages['input_norm'] @ weights.in_proj_z.T)
        gamma=bf16(weights.delta_norm)
        graph=LogicalGraph()
        if args.with_post_layer:
            z=graph.project('in_proj_z',bf16(stages['input_norm']),packed['in_proj_z'],scales['in_proj_z'])
            record['scope']='official-weight post-readout decoder suffix including z/out projections, residuals, post RMSNorm and fused FFN, seq32'
        normalized=graph.norm('delta_output_norm',core.reshape(-1,config.value_head_dim),
                              gamma,config.rms_norm_eps).reshape(core.shape)
        def gate(g):
            silu=g.add(1,g.sigmoid(1),dtype='bf16')
            return g.add(0,silu,dtype='bf16')
        gated=graph.vector_tiles('delta_output_gate',[(normalized,'bf16'),(z,'bf16')],gate)
        names=['normalized','gated'];outputs=[normalized,gated]
        if args.with_post_layer:
            projected=graph.project('out_proj',gated,packed['out_proj'],scales['out_proj'])
            residual=graph.vector_tiles('residual0',[(x,'bf16'),(projected,'bf16')],
                lambda g:g.add(0,1,kind='add',dtype='bf16'))
            postnorm=graph.norm('post_attention_norm',residual,bf16(1+weights.post_attention_norm),config.rms_norm_eps)
            down=graph.ffn(postnorm,packed,scales)
            result=graph.vector_tiles('output',[(residual,'bf16'),(down,'bf16')],
                lambda g:g.add(0,1,kind='add',dtype='bf16'))
            names+=['z','out_projection','residual0','post_attention_norm','down','output']
            outputs += [z,projected,residual,postnorm,down,result]
        exe,env,binary=compile_graph(graph,outputs,out,args.build_dir.resolve(),
            args.target_config.resolve(),automatic_vector_policy=True,
            module_attrs=['ftlpu.ffn_schedule = "fused"'])
        record['signatures']={name:hashlib.sha256(path.read_bytes()).hexdigest()
            for name,path in dict(compiler=exe('compiler','ftlpu-compile'),
                runner=exe('runtime','compiled_stage_file_runner'),program=binary,target=args.target_config).items()}
        run([exe('runtime','compiled_stage_file_runner'),binary,out/'inputs.txt',out/'actual',
             out/'runtime.pipeline.csv'],out/'execution.log',env)
        rows=core.reshape(-1,config.value_head_dim).astype('f8')
        norm=(rows/np.sqrt(np.mean(rows*rows,axis=1,keepdims=True)+config.rms_norm_eps)*gamma).reshape(core.shape)
        reference_z=(bf16(stages['input_norm']) @ weights.in_proj_z.T) if args.with_post_layer else z
        expected=[norm,norm*reference_z/(1+np.exp(-reference_z.astype('f8')))]
        if args.with_post_layer:
            projection=expected[1].astype('f4') @ weights.out_proj.T
            residual=x+projection
            postnorm=(residual/np.sqrt(np.mean(residual*residual,axis=1,keepdims=True)+config.rms_norm_eps)
                      *bf16(1+weights.post_attention_norm))
            gate=postnorm @ weights.gate_proj.T
            up=postnorm @ weights.up_proj.T
            down=(gate/(1+np.exp(-gate))*up) @ weights.down_proj.T
            expected += [reference_z,projection,residual,postnorm,down,residual+down]
        errors={}
        for i,(name,reference) in enumerate(zip(names,expected)):
            actual=(np.fromfile(out/f'actual.{i}.bin','<u2').astype('u4')<<16).view('f4').reshape(reference.shape)
            diff=actual.astype('f8')-reference
            errors[name]=dict(nrmse=float(np.linalg.norm(diff)/np.linalg.norm(reference)),
                cosine=float(np.vdot(actual.astype('f8'),reference)/np.linalg.norm(actual)/np.linalg.norm(reference)),
                max_abs=float(np.max(abs(diff))))
        record['errors']=errors
        run([exe('runtime','ftlpu_icu_program_export'),out/'actual.runtime.ftlpu',out/'runtime_icu_programs',
             '--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments'],out/'export.log',env)
        record['status']='passed' if all(e['nrmse']<=limit and e['cosine']>=.999 for e in errors.values()) else 'numerical_validation_failed'
        if record['status']!='passed':raise AssertionError(errors)
    except Exception as error:
        if record['status']=='preparing':record['status']='failed'
        record['error']=str(error);raise
    finally:
        (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True)


if __name__=='__main__':main()
