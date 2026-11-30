"""Verify a tagged MoE slot snapshot through mHC post and the next hc_pre."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from deepseek_v41_indexer_test import execute
from deepseek_v41_mhc_test import collapse, expand, metric
from deepseek_v41_qkv_reference import REVISION
from deepseek_v41_routed_expert_test import RESULTS, reference_projection
from deepseek_v41_expert_scale_check import unpack
from deepseek_v41_swa_test import Model
from import_hf_decoder_layer import bf16, read_bf16


def passed(path):
    record = json.loads(path.read_text())
    if record['status'] != 'passed':
        raise ValueError(f'{path}: {record["status"]}')
    return record


def expert_slots(directories, ids, tokens, hidden):
    rows = {int(token): i for i, token in enumerate(tokens)}
    filled = np.zeros((len(tokens), ids.shape[1]), dtype=bool)
    values = np.empty((*filled.shape, hidden), dtype='f4')
    reference = np.empty_like(values)
    for directory in directories:
        summary = passed(directory/'multirow_summary.json')
        expert = summary['expert']
        if summary['layer'] != 1:
            raise ValueError(f'Expected a layer 1 expert in {directory}')
        addr = np.argwhere(ids == expert)
        np.testing.assert_array_equal(addr, np.column_stack((summary['tokens'], summary['slots'])))
        with np.load(directory/'reference.npz') as saved:
            down = saved['down']
        scatter = np.memmap(directory/'scatter/token_slot.bf16', dtype='<u2', mode='r',
                            shape=(*ids.shape, hidden))
        for j, (token, slot) in enumerate(addr):
            if token not in rows:
                continue
            i = rows[token]
            if filled[i, slot] or np.any(scatter[token, slot] == 0x7fc1):
                raise ValueError(f'Missing or duplicate slot write for {token=}, {slot=}')
            values[i, slot] = (scatter[token, slot].astype('<u4') << 16).view('<f4')
            reference[i, slot] = down[j]
            filled[i, slot] = True
    if not filled.all():
        missing = [(int(tokens[r]), int(s), int(ids[tokens[r], s])) for r,s in np.argwhere(~filled)]
        raise ValueError(f'Missing (token, slot, expert): {missing}')
    return values, reference


def checkpoint_slots(root, route, pre, base, ids, tokens, hidden):
    """Independent fixture for the combine kernel while full tagged scatter is under test."""
    seq, topk = ids.shape
    x = read_bf16(pre/'actual.0.bin', (hidden,seq)).T[tokens]
    router_weights = np.fromfile(route/'normalize/actual.0.bin','<f4').reshape(topk,seq).T[tokens]
    config = json.loads((root/'deepseek_v41_flash_assessment/official_config.json').read_text())['text_config']
    intermediate = config['moe_intermediate_size']
    limit = float(config['swiglu_limit'])
    slots = np.empty((len(tokens),topk,hidden),dtype='f4')
    for expert in np.unique(ids[tokens]):
        directory = base/'weights'/f'expert_{expert}'
        if not directory.is_dir():
            directory = root/'deepseek_v41_flash_layer1_routed_expert_prefill/weights'
        manifest = json.loads((directory/'provenance.json').read_text())
        assert manifest['revision']==REVISION and manifest['expert']==int(expert) and manifest['layer']==1
        row, slot = np.nonzero(ids[tokens]==expert)
        gate = reference_projection(x[row],unpack(directory,manifest,'w1',intermediate,hidden)[0])
        up = reference_projection(x[row],unpack(directory,manifest,'w3',intermediate,hidden)[0])
        gate = np.minimum(gate,limit)
        weighted = bf16(router_weights[row,slot,None]*(gate/(1+np.exp(-gate))*np.clip(up,-limit,limit)))
        slots[row,slot] = reference_projection(weighted,unpack(directory,manifest,'w2',hidden,intermediate)[0])
    return slots


def combined_reference(slots, shared, ids):
    # The checkpoint implementation visits experts in ascending ID order.
    order = np.argsort(ids, axis=1)
    total = np.zeros_like(shared)
    for j in range(order.shape[1]):
        total += slots[np.arange(len(order)), order[:, j]]
    return bf16(total + shared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=RESULTS)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--token', type=int, help='Zero-based token; omit to verify all S32 slots')
    parser.add_argument('--checkpoint-slot-control', action='store_true',
                        help='Isolated combine control with reference expert slots from the real checkpoint')
    args = parser.parse_args()
    prefix = 'deepseek_v41_flash_layer1_'
    pre = args.root/(prefix+'pre_moe_prefill')
    route = args.root/(prefix+'router_prefill')
    shared = args.root/(prefix+'shared_expert_prefill')
    base = args.root/(prefix+'moe_prefill')
    upstream = passed(pre/'summary.json')
    routing = passed(route/'summary.json')
    shared_run = passed(shared/'summary.json')
    seq, hidden = upstream['outputs']['moe_input']
    source_hash = hashlib.sha256((pre/'actual.0.bin').read_bytes()).hexdigest()
    assert routing['input_sha256'] == shared_run['input_sha256'] == source_hash
    assert routing['revision'] == shared_run['revision'] == REVISION
    assert seq == routing['sequence'] == shared_run['tokens'] and routing['k'] == 6
    if args.token is not None and not 0 <= args.token < seq:
        parser.error(f'--token must be in [0, {seq})')
    tokens = np.arange(seq) if args.token is None else np.array([args.token])
    ids = np.fromfile(route/'select/ids.u32', '<u4').reshape(seq, routing['k'])
    name = 'seq'+str(seq) if args.token is None else 'token'+str(args.token)
    if args.checkpoint_slot_control:
        slots = checkpoint_slots(args.root, route, pre, base, ids, tokens, hidden)
        gold_slots = slots
        name += '_combine_control'
        scope = 'Isolated hardware combine and mHC post/pre with checkpoint-reference routed expert inputs and actual shared output.'
    else:
        directories = []
        for directory in [args.root/(prefix+'routed_expert_prefill'), *sorted((base/'routed').glob('expert_*'))]:
            p = directory/'multirow_summary.json'
            if p.exists() and json.loads(p.read_text())['expert'] in ids[tokens]:
                directories.append(directory)
        slots, gold_slots = expert_slots(directories, ids, tokens, hidden)
        scope = ('Device sum of six already-weighted tagged slots plus shared expert, mHC post and next hc_pre. '
                 'Expert/Router stages are separate executions joined by diagnostic files.')
    out = (base/name).resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.target_config = pre/'target_config.json'
    model = Model(out, False)
    for i in range(routing['k']):
        model.input('slot'+str(i), slots[:, i])
    shared_value = np.load(shared/'actual.down.npy')[tokens]
    model.input('shared', shared_value)
    names = list(upstream['outputs'])
    inputs = {}
    for name in ('attention_residual', 'ffn_post', 'ffn_comb', 'ffn_pre'):
        shape = upstream['outputs'][name]
        inputs[name] = read_bf16(pre/f'actual.{names.index(name)}.bin',
                                 (int(np.prod(shape[1:])), seq)).T.reshape(shape)[tokens]
        model.input(name, inputs[name])
    shape = (len(tokens), hidden)
    term = 'slot0'
    for i, operand in enumerate([f'slot{s}' for s in range(1, routing['k'])]+['shared']):
        final = operand == 'shared'
        term = model.op('moe' if final else 'partial'+str(i), 'vector_alu', [operand, term], shape,
                        'kind="add",use_immediate=false,immediate=0.0:f32,reduce=false,ftlpu.vector_require_fp32',
                        'bf16' if final else 'f32')
    model.op('next_residual', 'hc_post', [term, 'attention_residual', 'ffn_post', 'ffn_comb'],
             inputs['attention_residual'].shape, generic=True)
    model.op('next_collapsed', 'hc_pre', ['next_residual', 'ffn_pre'], shape, generic=True)
    local = slots[:,0].copy()
    for slot in range(1,routing['k']):
        local += slots[:,slot]
    local = bf16(local + shared_value)
    moe = combined_reference(gold_slots, np.load(shared/'down.expected.npy')[tokens], ids[tokens])
    residual = expand(moe, inputs['attention_residual'], inputs['ffn_post'], inputs['ffn_comb'])
    gold = dict(moe=moe, next_residual=residual, next_collapsed=collapse(residual, inputs['ffn_pre']))
    record, actual = execute(args, model, list(gold), gold, dict.fromkeys(gold,'bf16'),
        scope,
        dict(layer=1, tokens=tokens.tolist(), slots=int(ids[tokens].size), expert_ids=ids[tokens].tolist(),
             slot_source='checkpoint_reference' if args.checkpoint_slot_control else 'device_tagged_scatter',
             limits=dict(relative_l2=.01, cosine=.9999), input_sha256=source_hash), export_columns=False)
    try:
        record['local'] = dict(moe=metric(actual['moe'], local),
                               moe_bf16_mismatches=int(np.count_nonzero(actual['moe'] != local)))
        np.testing.assert_array_equal(actual['moe'], local, err_msg='FP32 slot sum and BF16 output boundary')
        local_residual = expand(actual['moe'], inputs['attention_residual'],
                                inputs['ffn_post'], inputs['ffn_comb'])
        local_collapsed = collapse(actual['next_residual'], inputs['ffn_pre'])
        record['local']['next_residual'] = metric(actual['next_residual'], local_residual)
        record['local']['next_collapsed'] = metric(actual['next_collapsed'], local_collapsed)
        # The pre mix paired with the four streams is produced by the L1 FFN
        # mHC. Persist both as logical tensors for the standard L2 entry.
        np.save(out/'incoming_pre.npy', inputs['ffn_pre'], allow_pickle=False)
        record['next_layer_inputs'] = dict(
            residual='actual.next_residual.npy', incoming_pre='incoming_pre.npy',
            residual_sha256=hashlib.sha256((out/'actual.next_residual.npy').read_bytes()).hexdigest(),
            incoming_pre_sha256=hashlib.sha256((out/'incoming_pre.npy').read_bytes()).hexdigest())

        for value in [*record['metrics'].values(), *(record['local'][k] for k in gold)]:
            if not (value['finite'] and value['relative_l2'] <= .01 and value['cosine'] >= .9999):
                raise ValueError(f'Failed numerical acceptance: {value}')
        record['status'] = 'passed'
    except Exception as error:
        record.update(status='failed', error=str(error))
        raise
    finally:
        (out/'summary.json').write_text(json.dumps(record, indent=2)+'\n')


if __name__ == '__main__':
    main()
