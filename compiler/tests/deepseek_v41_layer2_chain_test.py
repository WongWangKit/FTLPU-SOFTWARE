"""Cold seq32 CSA owner or reuse integration through the MoE input, with device outputs at boundaries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from deepseek_v41_swa_test import Model
from deepseek_v41_layer2_chain_acceptance import accept
from deepseek_v41_indexer_test import execute
from deepseek_v41_qkv_reference import norm
from import_hf_decoder_layer import read_bf16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=Path('build-ftlpu-vs2026-direct'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--layer', type=int, choices=(2,3,14,20), default=2)
    args = parser.parse_args()
    def result(name):
        return args.results.resolve() / ('deepseek_v41_flash_layer2_' + name + '_prefill')

    decoder=args.layer==20
    decoder_base=args.results.resolve()/'deepseek_v41_flash_layer20_attention'
    entry = decoder_base/'entry' if decoder else result('mhc_entry')
    args.target_config = entry / 'target_config.json'
    package = decoder_base if decoder else result('pre_moe')
    weights = package / ('output_weights' if decoder else 'weights_combined')
    attention = decoder_base if decoder else result('sparse_attention')
    comp_weights=(decoder_base.parent/'deepseek_v41_flash_layer20_global_kv' if decoder else result('compressor'))/'weights'
    index_weights=(decoder_base.parent/'deepseek_v41_flash_layer20_indexer' if decoder else result('indexer'))/'weights'
    engram = None
    if args.layer == 14:
        package = args.results.resolve()/'deepseek_v41_flash_layer14_attn_prefill'
        engram = package/'engram'
        entry = package/'connected'/'entry'
        attention = package
        weights = package/'weights'
        comp_weights = package/'compressor_weights'
        index_weights = package/'indexer_weights'
        args.target_config = package/'global_kv'/'target_config.json'
    reuse = args.layer == 3
    owner_inputs = None
    if reuse:
        package = args.results.resolve()/'deepseek_v41_flash_layer3_attn_prefill'
        entry = package/'entry'
        attention = package
        weights = package/'weights'
        args.target_config = entry/'target_config.json'
        owner = result('pre_moe')/'connected'
        owner_inputs = (owner/'global',owner/'indexer')
        assert json.loads((owner/'summary.json').read_text())['status']=='passed'
    root = package/'connected'
    root.mkdir(parents=True, exist_ok=True)
    report = root/'summary.json'
    config=args.results.resolve()/'deepseek_v41_flash_assessment/official_config.json'
    common = ['--build-dir', args.build_dir.resolve(), '--target-config', args.target_config]

    def invoke(script, stage, options):
        folder = root / stage
        folder.mkdir(exist_ok=True)
        cmd = [sys.executable, Path(__file__).with_name('deepseek_v41_' + script + '.py'),
               '--output-dir', folder, *options]
        print('Running', stage, flush=True)
        report.write_text(json.dumps(dict(status='running',stage=stage)))
        with (folder / 'test.log').open('w') as log:
            result = subprocess.run(list(map(str, cmd)), stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            report.write_text(json.dumps(dict(status='failed',stage=stage,log=str(folder/'test.log'))))
            result.check_returncode()

    if engram is not None:
        producer = json.loads((engram/'summary.json').read_text())
        assert producer['status'] == 'passed' and producer['raw_macro'] and producer['device_lookup']
        manifest = json.loads((engram/'compile_manifest.json').read_text())
        target_hash = sha256(args.target_config.read_bytes()).hexdigest()
        assert target_hash in [v for k,v in manifest.items() if Path(k).name=='target_config.json']
        updated = read_bf16(engram/'actual.0.bin', (4*5120,32)).T.reshape(32,4,5120)
        np.save(root/'engram_residual.npy', updated)
        invoke('mhc_test', 'entry', [*common, '--stage', 'entry', '--weight-branch', 'attn',
               '--weights', weights, '--residual', root/'engram_residual.npy'])
    data = json.loads((entry / 'summary.json').read_text())
    assert data['status'] == 'passed' and data['layer'] == args.layer and data['tokens'] == 32
    slot = data['outputs'].index('collapsed')
    x = read_bf16(entry / f'actual.{slot}.bin', (5120, 32)).T
    residual = read_bf16(entry / 'x.bin', (32, 4, 5120))
    np.save(root / 'residual.npy', residual)
    gamma = read_bf16(weights / 'attn_norm.bin', (5120,))
    report.write_text(json.dumps(dict(status='running',stage='norm')))
    folder = root / 'norm'
    folder.mkdir(exist_ok=True)
    model = Model(folder, False)
    model.input('collapsed', x)
    model.input('gamma', gamma)
    model.op('normalized', 'rms_norm', ['collapsed', 'gamma'], x.shape, 'axis=1:i64,epsilon=1.0e-20:f32')
    expected = norm(x, gamma, 1e-20)
    record, _ = execute(args, model, ['normalized'], {'normalized': expected},
                        {'normalized': 'bf16'}, f'Layer{args.layer} attention input RMSNorm')
    error = record['metrics']['normalized']
    assert error['finite'] and error['relative_l2'] < .01 and error['cosine'] > .9999, error
    record['status'] = 'passed'
    (folder / 'summary.json').write_text(json.dumps(record, indent=2))

    if reuse:
        global_run,index_run = owner_inputs
        invoke('layer2_qkv_test','qkv',[*common,'--weights',weights,'--normalized-input',folder/'actual.normalized.npy'])
        invoke('sparse_attention_test','core',[*common,'--fixture','layer-reuse','--consumer-weights',weights,
               '--indexer',index_run,'--global-kv',global_run,'--qkv-run',root/'qkv'])
    else:
        invoke('decoder_global_kv_test' if decoder else 'global_kv_test', 'global', [*common,'--weights',comp_weights,
               '--normalized-prefix' if decoder else '--prefill-input',folder/'actual.normalized.npy'])
        invoke('indexer_test', 'indexer', [*common, '--weights', index_weights,
               '--compressor', root/'global'])
        branches = ['--indexer', root/'indexer', '--global-kv', root/'global']
        qkv_extra=[];core_extra=['--fixture','csa-owner','--consumer-weights',attention/'weights']
        if not decoder:
            invoke('sparse_attention_reference','reference',['--weights',attention/'weights',*branches])
            qkv_extra=core_extra=['--reference',root/'reference']
        invoke('layer2_qkv_test','qkv',[*common,'--weights',attention/'weights','--input-run',root/'global',*qkv_extra])
        invoke('sparse_attention_test','core',[*common,*branches,'--qkv-run',root/'qkv',*core_extra])
    invoke('layer2_pre_moe_test', 'tail', [*common, '--weights', weights,
           '--model-config', config,
           '--context-run', root/'core', '--residual', root/'residual.npy'])
    extra_weights={'attn_':attention/'weights','comp_':comp_weights,'idx_':index_weights} if decoder else None
    if engram is not None:
        extra_weights = {'comp_':comp_weights, 'idx_':index_weights}
    accept(root,entry,weights,config,extra_weights,engram,owner_inputs)


if __name__ == '__main__':
    main()
