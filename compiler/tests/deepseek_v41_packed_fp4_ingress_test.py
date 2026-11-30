"""Verify two K32 blocks of a checkpoint expert in the physical MXM WS buffers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from deepseek_v41_qkv_norm_test import run
from deepseek_v41_qkv_reference import REVISION
from deepseek_v41_routed_expert_test import unpack
from import_hf_decoder_layer import bf16_bits,read_bf16


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('weights','build-dir','output-dir','router'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--projection',choices=('w1','w3'),default='w1',
                        help='Input projection fed by a real pre-MoE activation')
    parser.add_argument('--compiler',type=Path,help='Compiler executable when the runtime is built separately')
    a=parser.parse_args()
    out=a.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((a.weights/'provenance.json').read_text())
    role=a.projection
    entry=manifest['tensors'][role+'.weight']
    scale=manifest['tensors'][role+'.scale']
    assert manifest['revision']==REVISION and not manifest.get('shared')
    assert entry['name']==f"layers.{manifest['layer']}.ffn.experts.{manifest['expert']}.{role}.weight"
    n,half_k=entry['shape']
    k=2*half_k
    reference,scale_codes=unpack(a.weights,manifest,role,n,k)
    gold=bf16_bits(reference[:32,:64].reshape(32,2,32).transpose(1,0,2))
    # The fixture exercises both K banks and distinct per-output channel scales.
    assert np.any(scale_codes[:32,0]!=scale_codes[:32,1]) and np.unique(scale_codes[:32,:2]).size>1
    router=json.loads((a.router/'summary.json').read_text())
    assert router['status']=='passed' and router['layer']==manifest['layer']
    ids=np.fromfile(a.router/'select/ids.u32','<u4').reshape(router['sequence'],router['k'])
    token=int(np.nonzero(ids==manifest['expert'])[0][0])
    source=Path(router['input_source'])
    assert hashlib.sha256(source.read_bytes()).hexdigest()==router['input_sha256']
    x=read_bf16(source,(k,router['sequence']))[:64,token].copy()
    activation=out/'activation64.bf16'
    bf16_bits(x).tofile(activation)
    expected=np.zeros(32,'f4')
    for g in range(2):
        partial=np.zeros_like(expected)
        for i in range(g*32,(g+1)*32):
            partial+=reference[:32,i]*x[i]
        expected+=partial
    build=a.build_dir.resolve()/'runtime'
    record=dict(status='running',revision=REVISION,layer=manifest['layer'],expert=manifest['expert'],projection=role,
                source_shape=[n,k],tested_shape=[32,64],scale_shape=[32,2],
                token=token,activation_source=str(source),activation_source_sha256=router['input_sha256'],
                scope='Resident MEM: packed checkpoint E2M1 and UE8M0 to the RTL weight pipeline, two K32 BF16 dot products and FP32 accumulation. Test initializes SRAM; excludes DDR payload transfer and the remaining projection tiles.',
                weights_sha256=entry['sha256'],scales_sha256=scale['sha256'],raw_macro=True)
    report=out/'summary.json'
    report.write_text(json.dumps(record,indent=2))
    try:
        runner=build/'packed_fp4_weight_file_runner.exe'
        compiler=(a.compiler or build.parent/'compiler/ftlpu-compile.exe').resolve()
        command=out/'weight_tile.command.mlir'
        image=out/'program.ftlpu'
        steps={'fixture':[runner,'--emit-command',command],
               'compile':[compiler,'--input',command,'--input-stage','command','--icu-compression','raw-macro',
                          '--output',image],
               'execution':[runner,a.weights/entry['file'],a.weights/scale['file'],k,activation,out,image]}
        record['commands']={name:list(map(str,args)) for name,args in steps.items()}
        record['runner_sha256']=hashlib.sha256(runner.read_bytes()).hexdigest()
        for name,args in steps.items():
            run(args,out/(name+'.log'))
        actual=np.fromfile(out/'weight_buffer.bf16','<u2').reshape(gold.shape)
        np.testing.assert_array_equal(actual,gold)
        accumulated=np.fromfile(out/'accumulator.f32','<f4')
        np.testing.assert_array_equal(accumulated.view('u4'),expected.view('u4'))
        run([build/'ftlpu_icu_program_export.exe',out/'program.ftlpu',out/'runtime_icu_programs'],out/'export.log')
        icu=out/'runtime_icu_programs'
        with (icu/'index.csv').open(newline='') as file:
            active_queues=[r for r in csv.DictReader(file) if int(r['active'])]
        assert len(active_queues)==6
        for q in active_queues:
            with (icu/q['file']).open(newline='') as file:
                records=list(csv.DictReader(line for line in file if not line.startswith('#')))
            commands=[r for r in records if r['phase']=='execution']
            assert commands and all('encoding=packed_macro' in r['details'] for r in commands),q['file']
        with (out/'runtime.pipeline.csv').open(newline='') as file:
            events=list(csv.DictReader(file))
        loads=[e for e in events if e['resource']=='MXM.E0.Load']
        def issues(e):
            return (int(e['end'])-int(e['start']))*(int(e['inner_count'])*int(e['outer_count'])-int(e['skip_first']))
        params=sum(issues(e) for e in loads if 'param_ue8m0' in e['detail'])
        packed=sum(issues(e) for e in loads if 'packed_fp4_e2m1' in e['detail'])
        assert (params,packed)==(64,64),(params,packed)
        end=max(int(e['end'])+(int(e['inner_count'])-1)*int(e['inner_interval'])+
                (int(e['outer_count'])-1)*int(e['outer_interval']) for e in events)
        cold,net=map(int,(out/'cycles.txt').read_text().split())
        assert 0 < net <= cold and end <= cold
        active=sum(issues(e) for e in events if e['resource']=='MXM.E0.Compute')
        assert active==2 and not any(e['resource'].startswith('VXM.') for e in events)
        util=dict(period_cycles=cold, mxm=active/(2*cold), vxm=0.,
                  compute_window=dict(cycles=net,mxm=active/(2*net),vxm=0.),
                  active={'MXM.E0.Compute':active,'MXM.W0.Compute':0},
                  scope='LPU32 two WS units. On-chip inputs. Cold includes timed iMEM loading; net counts ICU compute-enabled physical ticks.')
        (out/'fu_utilization.json').write_text(json.dumps(util,indent=2))
        record.update(status='passed',compiler_entry='command',compiler_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),
                      bf16_mismatches=0,checked_weights=actual.size,fp32_accumulator_mismatches=0,checked_outputs=32,
                      parameter_loads=params,packed_loads=packed,trace_end_exclusive=end,
                      program_sha256=hashlib.sha256((out/'program.ftlpu').read_bytes()).hexdigest())
        (out/'failed.pipeline.csv').unlink(missing_ok=True)
    except Exception as exc:
        record.update(status='failed',error=str(exc))
        raise
    finally:
        report.write_text(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
