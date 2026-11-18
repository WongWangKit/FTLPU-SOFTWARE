"""Validate two cached decode calls of the same Qwen3-Next CModel fixture."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3NextForCausalLM

from qwen3_5_logical_graph import LogicalGraph
from run_qwen3_next_mini import (ROWS, WIDTH, DecodeGraph, DecodeHeadNorm, FullAttentionStage, GdnInputGraph,
                                GraphStages, LinearStage, MoeStage, Stage, add,
                                array, bf16, error_metrics, linear_weights, quantize_matrix)


def sample(rng, shape):
    return bf16(rng.normal(0, .05, shape).astype(np.float32))


class LinearDecodeStage:
    def __init__(self, activation, layer, config, directory, tools, target, rng):
        weights, packed, scales, c = linear_weights(layer, config)
        graph = DecodeGraph()
        n = graph.norm('input_norm', activation, 1 + weights.input_norm, c.rms_norm_eps)
        qkv = graph.project('in_proj_qkv', n, packed['in_proj_qkv'], scales['in_proj_qkv'])
        z = graph.project('in_proj_z', n, packed['in_proj_z'], scales['in_proj_z'])
        beta, logdecay = graph.gates(n, packed, scales, weights.dt_bias, weights.a_log)
        decay = graph.vector_tiles('delta_decay', [(logdecay, 'f32')], lambda v: v.add(0, kind='exp', immediate=0))
        self.front = GraphStages(graph, [qkv, z, decay, beta], [activation], directory/'front', tools, target)

        window = sample(rng, (ROWS, c.conv_width))
        graph = GdnInputGraph()
        q, k, v = graph.normalize_qkv(graph.conv(window, weights.conv1d), c)
        q, k, v = (value[c.conv_kernel_size-1:c.conv_kernel_size] for value in (q, k, v))
        self.conv = GraphStages(graph, [q, k, v], [window], directory/'conv', tools, target)

        graph = LogicalGraph()
        q, k, v = [sample(rng, (1, c.value_width)) for _ in range(3)]
        alpha, beta = [sample(rng, (1, c.num_value_heads)) for _ in range(2)]
        state = sample(rng, (c.num_value_heads*c.key_head_dim, c.value_head_dim))
        core, updated = graph.delta(q, k, v, alpha, beta, state, c)
        self.delta = Stage(graph, [core, updated], [(x, 'bf16') for x in (q, k, v)] +
                           [(x, 'f32') for x in (alpha, beta, state)], directory/'delta', tools, target)

        graph = DecodeGraph()
        core_in, z_in = [sample(rng, (1, c.value_width)) for _ in range(2)]
        self.core_norm = DecodeHeadNorm('delta_output_norm', weights.delta_norm, c.rms_norm_eps, rng,
                                        directory/'core_norm', tools, target)
        residual = add(graph, activation, graph.delta_output_projection(core_in, z_in, packed, scales))
        norm = graph.norm('post_norm', residual, 1 + weights.post_attention_norm, c.rms_norm_eps)
        self.back = GraphStages(graph, [residual, norm], [activation, core_in, z_in], directory/'back', tools, target)
        self.width = c.conv_width
        self.kernel_size = c.conv_kernel_size

    def __call__(self, directory, activation, cache):
        history, state = cache
        qkv, z, decay, beta = self.front(directory/'front', activation)
        if not 0 < len(history) < self.kernel_size or history.shape[1] != self.width:
            raise ValueError('invalid convolution history')
        window = np.concatenate((np.zeros((self.kernel_size-len(history)-1, self.width), dtype=np.float32), history, qkv))
        q, k, v = self.conv(directory/'conv', np.pad(window, ((0, ROWS-self.kernel_size), (0, 0))))
        core, next_state = self.delta(directory/'delta', q, k, v, decay, beta, state)
        core = self.core_norm(directory/'core_norm', core)
        return self.back(directory/'back', activation, core, z), (window[1:].copy(), next_state)


class ModelStages:
    def __init__(self, model, directory, tools, target, *, decode=False):
        self.model = model
        cfg = model.config
        self.rows = 1 if decode else ROWS
        rng = np.random.default_rng(42180 + self.rows)
        x, other = [sample(rng, (self.rows, WIDTH)) for _ in range(2)]
        self.attention, self.moe = [], []
        for i, layer in enumerate(model.model.layers):
            folder = directory/f'layer{i}'
            print(f'Compiling {directory.name} layer {i}', flush=True)
            if cfg.layer_types[i] == 'linear_attention':
                stage = LinearDecodeStage if decode else LinearStage
                attention = stage(x, layer, cfg, folder/'attention', tools, target, rng)
            elif decode:
                attention = {p: FullAttentionStage(x, layer, cfg, folder/f'attention-pos{p}', tools,
                                                  target, rng, position=p) for p in (8,9)}
            else:
                attention = FullAttentionStage(x, layer, cfg, folder/'attention', tools, target, rng)
            self.attention.append(attention)
            self.moe.append(MoeStage(layer.mlp, x, folder/'moe', tools))
        graph = LogicalGraph()
        self.add = Stage(graph, [add(graph, x, other)], [(x, 'bf16'), (other, 'bf16')], directory/'residual', tools, target)
        graph = DecodeGraph() if decode else LogicalGraph()
        w, scale = quantize_matrix(array(model.lm_head.weight))
        n = graph.norm('final_norm', x, 1 + array(model.model.norm.weight), cfg.rms_norm_eps)
        logits = graph.project('lm_head', n, w, scale)
        self.head = (GraphStages(graph, [logits], [x], directory/'head', tools, target) if decode
                     else Stage(graph, [logits], [(x, 'bf16')], directory/'head', tools, target))

    def run(self, directory, ids, *, cache=None, position=None, export_cache=False):
        valid = len(ids)
        x = np.zeros((self.rows, WIDTH), dtype=np.float32)
        x[:valid] = array(self.model.model.embed_tokens(torch.tensor(ids)))
        next_cache = []
        routing = 0
        for i, (attention, moe) in enumerate(zip(self.attention, self.moe, strict=True)):
            print(f'Running {directory.name} layer {i}', flush=True)
            work = directory/f'layer{i}'
            if cache is not None:
                if isinstance(attention, dict):
                    (residual, norm), saved = attention[position](work/'attention', x, cache=cache[i])
                else:
                    (residual, norm), saved = attention(work/'attention', x, cache[i])
            elif export_cache:
                (residual, norm), saved = attention(work/'attention', x, prefill_tokens=valid)
            else:
                residual, norm = attention(work/'attention', x)
            if export_cache or cache is not None:
                next_cache.append(saved)
                keys = ('key', 'value') if isinstance(attention, (dict, FullAttentionStage)) else ('conv', 'state')
                np.savez(work/'cache.npz', **dict(zip(keys, saved, strict=True)))
            x, = self.add(work/'residual', residual, moe(work/'moe', norm))
            with (work/'moe/selected.csv').open(newline='', encoding='utf-8') as stream:
                selected = np.array([int(row['expert']) for row in csv.DictReader(stream)]).reshape(self.rows, -1)
            w = self.model.model.layers[i].mlp.gate.weight.float()
            ref = torch.nn.functional.linear(torch.from_numpy(norm[:valid]), w).numpy()
            order = np.argsort(-ref, axis=1, kind='stable')[:, :self.model.config.num_experts_per_tok]
            np.testing.assert_array_equal(selected[:valid], order)
            routing += order.size
        logits, = self.head(directory/'head', x)
        return logits[:valid], next_cache, routing


def cycles(directory):
    totals = dict(compiled_trace=0, native_epochs=0, moe_physical=0)
    for trace in directory.rglob('pipeline.csv'):
        if (trace.parent/'cycles.json').exists():
            continue
        with trace.open(newline='', encoding='utf-8') as stream:
            totals['compiled_trace'] += max(int(r['end']) + sum((int(r[d+'_count'])-1)*int(r[d+'_interval'])
                                              for d in ('inner','outer')) for r in csv.DictReader(stream))
    for path in directory.rglob('execution.json'):
        totals['native_epochs'] += json.loads(path.read_text())['cycles']
    for path in directory.rglob('cycles.json'):
        totals['moe_physical'] += json.loads(path.read_text())['physical_cycles']
    return dict(total=sum(totals.values()), **totals)


def compare(directory, actual, reference):
    expected = array(reference.logits[0, -1])
    last = actual[-1]
    metric = error_metrics(last, expected)
    actual_token, hf_token = int(last.argmax()), int(expected.argmax())
    np.savez(directory/'logits.npz', cmodel=last, hf=expected)
    if actual_token != hf_token or metric['relative_l2'] > .08 or metric['cosine'] < .995:
        raise AssertionError(f'{directory.name}: tokens {actual_token}, {hf_token}, logits {metric}')
    return dict(token=actual_token, hf_token=hf_token, **metric, max_abs=float(np.abs(last-expected).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('build', 'target-config', 'checkpoint', 'output-dir'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--baseline-dir', type=Path, help='Reuse a measured, matching 9-token prefix replay')
    parser.add_argument('--replay-prefix', type=int, nargs='+', help='Measure a standalone CModel prefix replay')
    parser.add_argument('--replay2-dir', type=Path, help='Reuse the matching second standalone prefix replay')
    parser.add_argument('--reuse-prefill', action='store_true',
                        help='Reload device states and logits from the completed prefill in the output directory')
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root/'report.json').unlink(missing_ok=True)
    suffix = '.exe' if os.name == 'nt' else ''
    tools = {k: args.build.resolve()/(v+suffix) for k,v in dict(graph='compiler/ftlpu-graph-compile',
        compile='compiler/ftlpu-compile', runner='runtime/compiled_stage_file_runner',
        gdn='runtime/gdn_native_chunkwise_test', moe='runtime/ftlpu-moe-run').items()}
    torch.set_num_threads(2)
    model = Qwen3NextForCausalLM.from_pretrained(args.checkpoint, attn_implementation='eager').eval().to(torch.bfloat16)
    checkpoint_hash = hashlib.sha256((args.checkpoint/'model.safetensors').read_bytes()).hexdigest()
    with torch.inference_mode():
        if args.replay_prefix:
            replay = ModelStages(model, root/'programs', tools, args.target_config.resolve())
            actual, _, _ = replay.run(root/'replay', args.replay_prefix)
            result = compare(root/'replay', actual, model(torch.tensor([args.replay_prefix]), use_cache=False))
            (root/'report.json').write_text(json.dumps(dict(status='passed', checkpoint_sha256=checkpoint_hash,
                prefix=args.replay_prefix, cycles=cycles(root/'replay'), **result), indent=2)+'\n')
            return
        decode = ModelStages(model, root/'programs/decode', tools, args.target_config.resolve(), decode=True)
        if not args.reuse_prefill or not (args.baseline_dir and args.replay2_dir):
            prefill = ModelStages(model, root/'programs/prefill', tools, args.target_config.resolve())
        prompt = [1, 7, 9, 13, 4, 2, 11, 5]
        work = root/'prefill'
        hf = model(torch.tensor([prompt]), use_cache=True)
        if args.reuse_prefill:
            if (work/'checkpoint.sha256').read_text().strip() != checkpoint_hash:
                raise ValueError('prefill checkpoint does not match')
            cache = []
            for i in range(4):
                with np.load(work/f'layer{i}/cache.npz') as data:
                    cache.append(tuple(data[name] for name in (('key','value') if i == 3 else ('conv','state'))))
            with np.load(work/'logits.npz') as data:
                actual = data['cmodel'][None,:]
            routes = 4*len(prompt)*model.config.num_experts_per_tok
        else:
            actual, cache, routes = prefill.run(work, prompt, export_cache=True)
        result = compare(work, actual, hf)
        (work/'checkpoint.sha256').write_text(checkpoint_hash+'\n')
        reports = [dict(mode='prefill', prefix=prompt.copy(), routing_slots=routes, cycles=cycles(work), **result)]
        for i in (1,2):
            next_id = reports[-1]['token']
            position = len(prompt)
            prompt.append(next_id)
            work = root/f'decode{i}'
            actual, cache, routes = decode.run(work, [next_id], cache=cache, position=position)
            hf = model(torch.tensor([[next_id]]), past_key_values=hf.past_key_values, use_cache=True)
            result = compare(work, actual, hf)
            reports.append(dict(mode='cached', prefix=prompt.copy(), routing_slots=routes, cycles=cycles(work), **result))
            print(f'decode {i}: {result}', flush=True)
        (root/'cached_steps.json').write_text(json.dumps(reports, indent=2)+'\n')
        for i in (1,2):
            entry = reports[i]
            work = root/f'replay{i}'
            if i == 1 and args.baseline_dir:
                before = json.loads((args.baseline_dir/'report.json').read_text())
                if (hashlib.sha256((args.baseline_dir/'model.safetensors').read_bytes()).hexdigest() != checkpoint_hash
                        or not before['device_attention'] or before['steps'][1]['prefix'] != entry['prefix']):
                    raise ValueError('prefix replay baseline does not match checkpoint and tokens')
                work = args.baseline_dir/'step1'
                with np.load(work/'logits.npz') as data:
                    token = int(data['cmodel'][-1].argmax())
            elif i == 2 and args.replay2_dir:
                prior = json.loads((args.replay2_dir/'report.json').read_text())
                if (prior['status'] != 'passed' or prior['checkpoint_sha256'] != checkpoint_hash
                        or prior['prefix'] != entry['prefix']):
                    raise ValueError('second prefix replay does not match checkpoint and tokens')
                work = args.replay2_dir/'replay'
                token = prior['token']
            else:
                actual, _, _ = prefill.run(work, entry['prefix'])
                token = compare(work, actual, model(torch.tensor([entry['prefix']]), use_cache=False))['token']
            assert token == entry['token']
            entry['replay_cycles'] = cycles(work)
            entry['replay_token'] = token
            entry['replay_over_cached'] = entry['replay_cycles']['total']/entry['cycles']['total']
    report = dict(status='passed', checkpoint_sha256=checkpoint_hash, device_attention=True,
        cycle_method='serial sum of compiled trace spans, native epoch cycles and MoE physical cycles; host transfers excluded',
        steps=reports)
    (root/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
