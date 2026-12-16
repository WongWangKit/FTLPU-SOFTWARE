"""B32/T1 short-context decoder acceptance through the normalized MoE input."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from deepseek_v41_indexer_test import execute
from deepseek_v41_qkv_reference import norm
from deepseek_v41_swa_test import Model
from import_hf_decoder_layer import read_bf16


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layer',type=int,choices=(2,3,14,20,21,24,36,39),required=True)
    p.add_argument('--hash-runtime',type=Path,default=Path('tmp/build-engram-index/runtime'),
                   help='Directory with the C++ host Engram history/hash executable')
    p.add_argument('--build-dir',type=Path,default=Path('build-ftlpu-vs2026-direct'))
    p.add_argument('--results',type=Path,default=Path('results'))
    p.add_argument('--run-root',type=Path,help='Separate device output tree, keeping --results for input fixtures')
    p.add_argument('--target-config',type=Path,help='Hardware for this run. Requires a separate --run-root.')
    p.add_argument('--step',type=int,default=1)
    stages=('engram','entry','norm','qkv','attention','global','indexer','core','tail','verify')
    p.add_argument('--from-stage',choices=stages,default='engram')
    p.add_argument('--through-qkv',action='store_true',help='Stop after locally verified Q and window KV while the shared producer is running')
    a=p.parse_args()
    results=a.results.resolve()
    package=results/f'deepseek_v41_flash_layer{a.layer}_attention'
    root=(a.run_root or results).resolve()/f'deepseek_v41_flash_layer{a.layer}_pre_moe_decode_b32'/f'step{a.step}'
    root.mkdir(parents=True,exist_ok=True)
    position=31+a.step
    assert 1<=a.step and position<128
    cfg=results/'deepseek_v41_flash_assessment/official_config.json'
    weights=package/'output_weights'
    qkv_weights=package/'weights'
    fixture_target=results/'deepseek_v41_flash_layer20_attention/entry/target_config.json'
    if a.layer==2:
        package=results/'deepseek_v41_flash_layer2_pre_moe_prefill'
        weights=package/'weights_combined'
        qkv_weights=results/'deepseek_v41_flash_layer2_sparse_attention_prefill/weights'
        fixture_target=results/'deepseek_v41_flash_layer2_mhc_entry_prefill/target_config.json'
    elif a.layer in (3,14):
        package=results/f'deepseek_v41_flash_layer{a.layer}_attn_prefill'
        weights=qkv_weights=package/'weights'
        fixture_target=package/('connected/entry' if a.layer==14 else 'entry')/'target_config.json'
    if a.target_config and (not a.run_root or a.run_root.resolve()==results):
        p.error('Choose a separate --run-root for an explicit hardware target')
    a.target_config=(a.target_config or fixture_target).resolve()
    a.qkv_weights=qkv_weights
    a.output_weights=weights
    common=['--build-dir',a.build_dir.resolve(),'--target-config',a.target_config]
    if a.through_qkv and stages.index(a.from_stage)>stages.index('qkv'):
        p.error('--through-qkv requires starting at or before qkv')
    def active(stage):
        return stages.index(stage)>=stages.index(a.from_stage)
    def invoke(script,stage,options):
        folder=root/stage
        folder.mkdir(exist_ok=True)
        cmd=[sys.executable,Path(__file__).with_name('deepseek_v41_'+script+'.py'),
             *common,'--output-dir',folder,*options]
        with (folder/'test.log').open('w') as log:
            subprocess.run(list(map(str,cmd)),stdout=log,stderr=subprocess.STDOUT,check=True)
    def progress(stage,status='running'):
        (root/'summary.json').write_text(json.dumps(dict(status=status,stage=stage,layer=a.layer,
            batch=32,sequence=1,position=position)))
    stage=a.from_stage
    try:
        if a.layer==14 and active('engram'):
            from deepseek_v41_engram_batch_decode_test import prepare_forked_lookup
            stage='engram';progress(stage)
            lookup=prepare_forked_lookup(package/'engram_lookup',a.hash_runtime.resolve(),
                root/'lookup',position,root.parent/f'step{a.step-1}')
            invoke('engram_test',stage,['--weights',package/'engram_weights',
                   '--lookup-source',lookup/'lookup.expected.bf16.bin','--table-manifest',lookup/'table_input.txt',
                   '--projection-consumer-overlap','--seed',417000+a.layer+a.step])
        if active('entry'):
            stage='entry';progress(stage)
            entry_weights=(['--weights',results/'deepseek_v41_flash_layer2_mhc_entry_prefill/weights']
                           if a.layer==2 else ['--weights',weights,'--weight-branch','attn'])
            if a.layer==14:
                engram=root/'engram'
                assert json.loads((engram/'summary.json').read_text())['status']=='passed'
                updated=read_bf16(engram/'actual.0.bin',(4*5120,32)).T.reshape(32,4,5120)
                np.save(root/'engram_residual.npy',updated)
                entry_weights+=['--residual',root/'engram_residual.npy']
            invoke('mhc_test','entry',[*entry_weights,'--stage','entry',
                   '--tokens',32,'--seed',415000+a.layer+(a.step-1)*100])
        entry=root/'entry'
        e=json.loads((entry/'summary.json').read_text())
        assert e['status']=='passed' and e['tokens']==32 and e['layer']==a.layer
        x=read_bf16(entry/'x.bin',(32,4,5120))
        np.save(root/'residual.npy',x)
        if active('norm'):
            stage='norm';progress(stage)
            folder=root/stage;folder.mkdir(exist_ok=True)
            m=Model(folder,False)
            value=read_bf16(entry/f"actual.{e['outputs'].index('collapsed')}.bin",(5120,32)).T
            gamma=read_bf16(weights/'attn_norm.bin',(5120,))
            m.input('collapsed',value);m.input('gamma',gamma)
            m.op('normalized','rms_norm',['collapsed','gamma'],value.shape,'axis=1:i64,epsilon=1.0e-20:f32')
            s,_=execute(a,m,['normalized'],{'normalized':norm(value,gamma,1e-20)},
                        {'normalized':'bf16'},'B32 attention input RMSNorm',dict(batch=32,sequence=1,layer=a.layer))
            err=s['metrics']['normalized']
            assert err['finite'] and err['relative_l2']<.01 and err['cosine']>.9999
            s['status']='passed';(folder/'summary.json').write_text(json.dumps(s,indent=2))
        if active('qkv'):
            stage='qkv';progress(stage)
            invoke('layer2_qkv_test',stage,['--weights',qkv_weights,
                   '--normalized-input',root/'norm/actual.normalized.npy','--batch-position',position])
        if a.through_qkv:
            progress('qkv','partial')
            return
        if active('core'):
            stage='attention';progress(stage)
            from deepseek_v41_decoder_batch_attention import run_attention
            run_attention(a,root,package,position,json.loads(cfg.read_text())['text_config'])
        if active('tail'):
            stage='tail';progress(stage)
            invoke('layer2_pre_moe_test',stage,['--weights',weights,'--model-config',cfg,
                   '--context-run',root/'core','--residual',root/'residual.npy',
                   *(['--entry-run',entry] if a.layer>=20 else [])])
        stage='verify';progress(stage)
        from deepseek_v41_decoder_batch_attention import accept_batch
        accept_batch(a,root,package,position,cfg)
    except Exception as error:
        (root/'summary.json').write_text(json.dumps(dict(status='failed',stage=stage,layer=a.layer,
            batch=32,sequence=1,position=position,error=str(error)),indent=2))
        raise


if __name__=='__main__':
    main()
