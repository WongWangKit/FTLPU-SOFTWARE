"""CSA integration through the MoE input, with device outputs at stage boundaries."""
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
from import_hf_decoder_layer import bf16, read_bf16


def owner_decode_input(previous, destination, position):
    """Retain the owner's accepted prefix and append a fresh logical BF16 input."""
    prefix = read_bf16(previous/'x.bin', (position, 5120))
    rng = np.random.default_rng(2002 + position)
    current = bf16(rng.normal(0, .2, (1, 5120)).astype('f4'))
    np.save(destination, np.concatenate((prefix, current)))


def owner_prefill_core_options(layer, producer, config):
    """Use the validated shared DDR table for the cold L20 B1/S32 owner."""
    tokens = producer['tokens']
    if (layer != 20 or producer['layer'] != layer or producer.get('batch', 1) != 1
            or tokens != 32 or producer.get('position', producer.get('start_pos')) != 0):
        return []
    ratio = config['compress_ratios'][layer]
    if (ratio != 1 or config['num_attention_heads'] != 64 or config['head_dim'] != 512
            or config.get('sliding_window', config.get('window_size', 0)) < tokens
            or tokens // ratio > config['index_topk']):
        return []
    return ['--shared-prefill']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=Path('build-ftlpu-vs2026-direct'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--layer', type=int, choices=(2,3,14,20,21,24,36,39), default=2)
    parser.add_argument('--decode-after-prefill', action='store_true',
                        help='L21 B1/T1, taking the L20 and L21 caches from the connected S32 runs')
    parser.add_argument('--verify-decode-only', action='store_true',
                        help='Recompute the reference and check saved decode programs and device outputs')
    args = parser.parse_args()
    if args.verify_decode_only:
        args.decode_after_prefill = True
    if args.decode_after_prefill and args.layer != 21:
        parser.error('The connected incremental fixture currently covers L21 reuse')
    def result(name):
        return args.results.resolve() / ('deepseek_v41_flash_layer2_' + name + '_prefill')

    decoder=args.layer>=20
    decoder_base=args.results.resolve()/f'deepseek_v41_flash_layer{args.layer}_attention'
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
    reuse = args.layer in (3,21,24,36,39)
    owner_inputs = None
    if reuse:
        package = decoder_base if decoder else args.results.resolve()/'deepseek_v41_flash_layer3_attn_prefill'
        entry = package/'entry'
        attention = package
        weights = package/('output_weights' if decoder else 'weights')
        args.target_config = entry/'target_config.json'
        owner = (args.results.resolve()/'deepseek_v41_flash_layer20_attention' if decoder else result('pre_moe'))/'connected'
        owner_inputs = (owner/'global',owner/'indexer')
        assert json.loads((owner/'summary.json').read_text())['status']=='passed'
    prefill = package/'connected'
    root = package/'connected_decode32' if args.decode_after_prefill else prefill
    root.mkdir(parents=True, exist_ok=True)
    report = root/'summary.json'
    config=args.results.resolve()/'deepseek_v41_flash_assessment/official_config.json'
    cfg=json.loads(config.read_text())['text_config']
    reindex=reuse and args.layer in cfg['index_source_layer_ids']
    if args.layer in (24,36,39):
        args.target_config=owner.parent/'entry'/'target_config.json'
        entry=root/'entry'
        if not reindex:
            source=max(i for i in cfg['index_source_layer_ids'] if i<=args.layer)
            index_run=args.results.resolve()/f'deepseek_v41_flash_layer{source}_attention/connected/indexer'
            owner_inputs=(owner_inputs[0],index_run)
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

    previous_qkv = None
    history = None
    tokens = 32
    if args.layer in (24,36,39):
        invoke('mhc_test','entry',[*common,'--stage','entry','--weight-branch','attn',
                                  '--seed',411120+args.layer,'--weights',weights])
    if args.decode_after_prefill:
        prior = json.loads((prefill/'summary.json').read_text())
        assert prior['status'] == 'passed' and prior['layer'] == args.layer
        position = prior['output_shape'][0]
        assert position == 32
        previous_qkv = prefill/'qkv'
        history = (entry, previous_qkv, *owner_inputs)
        tokens = 1
        entry = root/'entry'
        if args.verify_decode_only:
            accept(root, entry, weights, config, {'attn_':attention/'weights'},
                   owner_inputs=(root/'owner_global',root/'owner_indexer'), history=history)
            return
        invoke('mhc_test', 'entry', [*common, '--stage','entry','--weight-branch','attn',
               '--tokens',tokens,'--seed',412100+position,'--weights',weights])
        owner_decode_input(owner_inputs[0], root/'owner_prefix.npy', position)
        invoke('decoder_global_kv_test','owner_global', [*common,'--tokens',1,
               '--previous',owner_inputs[0],'--weights',comp_weights,
               '--normalized-prefix',root/'owner_prefix.npy'])
        invoke('indexer_test','owner_indexer', [*common,'--weights',index_weights,
               '--compressor',root/'owner_global','--previous-indexer',owner_inputs[1]])
        owner_inputs = (root/'owner_global', root/'owner_indexer')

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
    assert data['status'] == 'passed' and data['layer'] == args.layer and data['tokens'] == tokens
    slot = data['outputs'].index('collapsed')
    x = read_bf16(entry / f'actual.{slot}.bin', (5120, tokens)).T
    residual = read_bf16(entry / 'x.bin', (tokens, 4, 5120))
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
        if reindex:
            source_weights=args.results.resolve()/f'deepseek_v41_flash_layer{args.layer}_indexer/weights'
            invoke('indexer_test','indexer',[*common,'--weights',source_weights,'--shared-indexer',index_run,
                                             '--normalized-input',folder/'actual.normalized.npy'])
            index_run=root/'indexer'
            owner_inputs=(global_run,index_run)
        local_qkv = package/'weights'
        cache_args = ['--previous-qkv', previous_qkv] if previous_qkv is not None else []
        invoke('layer2_qkv_test','qkv',[*common,'--weights',local_qkv,'--normalized-input',folder/'actual.normalized.npy',*cache_args])
        invoke('sparse_attention_test','core',[*common,'--fixture','layer-reuse','--consumer-weights',local_qkv,
               '--indexer',index_run,'--global-kv',global_run,'--qkv-run',root/'qkv'])
    else:
        invoke('decoder_global_kv_test' if decoder else 'global_kv_test', 'global', [*common,'--weights',comp_weights,
               '--normalized-prefix' if decoder else '--prefill-input',folder/'actual.normalized.npy'])
        invoke('indexer_test', 'indexer', [*common, '--weights', index_weights,
               '--compressor', root/'global'])
        branches = ['--indexer', root/'indexer', '--global-kv', root/'global']
        qkv_extra=[];core_extra=['--fixture','csa-owner','--consumer-weights',attention/'weights']
        if decoder:
            producer = json.loads((root/'global'/'summary.json').read_text())
            core_extra.extend(owner_prefill_core_options(args.layer, producer, cfg))
        else:
            invoke('sparse_attention_reference','reference',['--weights',attention/'weights',*branches])
            qkv_extra=core_extra=['--reference',root/'reference']
        invoke('layer2_qkv_test','qkv',[*common,'--weights',attention/'weights','--input-run',root/'global',*qkv_extra])
        invoke('sparse_attention_test','core',[*common,*branches,'--qkv-run',root/'qkv',*core_extra])
    invoke('layer2_pre_moe_test', 'tail', [*common, '--weights', weights,
           '--model-config', config,
           '--context-run', root/'core', '--residual', root/'residual.npy',
           *(['--entry-run', entry] if decoder else [])])
    extra_weights=None
    if decoder:
        extra_weights={'attn_':attention/'weights'}
        if not reuse:
            extra_weights.update(comp_=comp_weights,idx_=index_weights)
    if engram is not None:
        extra_weights = {'comp_':comp_weights, 'idx_':index_weights}
    try:
        accept(root,entry,weights,config,extra_weights,engram,owner_inputs,history)
    except Exception as error:
        report.write_text(json.dumps(dict(status='failed',stage='acceptance',error=str(error)),indent=2))
        raise


if __name__ == '__main__':
    main()
