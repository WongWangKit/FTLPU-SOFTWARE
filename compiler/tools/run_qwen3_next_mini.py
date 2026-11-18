"""Compile and validate a four-layer Qwen3-Next smoke model.

The host looks up input embeddings and passes bytes between compiled stages.
The default path targets CModel for decoder math and the LM head. Explicit
host-attention modes allow routing and layer integration to be diagnosed when
an attention backend fails. Generation replays the prefix in one 32-row tile.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
from transformers import Qwen3NextConfig, Qwen3NextForCausalLM

from ftlpu_frontend.moe import MoeKernel, RoutingPolicy, recognize_moe, write_qwen3_next_operands
from qwen3_5_compiled_layer import bf16
from qwen3_5_full_attention import quantize
from qwen3_5_logical_graph import LogicalGraph
from qwen3_5_reference import Qwen35DeltaConfig, Qwen35DeltaWeights
from tensor_geometry import Value


ROWS = WIDTH = 32


def tensor(array):
    return torch.from_numpy(array.astype(np.float32)).to(torch.bfloat16)


def array(weight):
    return weight.detach().float().numpy().copy()


def bits(value, dtype='bf16'):
    if dtype == 'f32':
        return np.asarray(value, dtype='<f4').tobytes()
    return (bf16(np.asarray(value, dtype=np.float32)).view(np.uint32) >> 16).astype('<u2').tobytes()


def read_bf16(path, shape):
    return (np.fromfile(path, dtype='<u2').astype(np.uint32) << 16).view(np.float32).reshape(shape)


def quantize_matrix(value):
    scale = float(np.max(np.abs(value)) / 127) or 1.0
    packed = np.clip(np.rint(value / scale), -127, 127).astype(np.int8)
    return packed, scale


def run(args, log):
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run([str(arg) for arg in args], stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{log}:\n{log.read_text(encoding="utf-8", errors="replace")[-5000:]}')


class Stage:
    def __init__(self, graph, outputs, placeholders, directory, tools, target):
        self.directory = directory
        self.runner = tools['runner']
        self.outputs = [(value.shape, value.dtype) for value in outputs]
        directory.mkdir(parents=True, exist_ok=True)
        graph_source = graph.write(directory / 'graph', outputs)
        kernel = directory / 'kernel.mlir'
        self.binary = directory / 'stage.ftlpu'
        run([tools['graph'], '--input', graph_source, '--output', kernel, '--emit-kernel'], directory / 'import.log')
        source = kernel.read_text(encoding='utf-8')
        kernel.write_text(source.replace('module {', 'module attributes {ftlpu.vector_bf16_spill = true} {', 1),
                          encoding='utf-8')
        compile_stage(tools, target, kernel, self.binary)
        self.inputs = (directory / 'inputs.txt').read_text(encoding='utf-8').splitlines()
        self.placeholders = []
        for value, dtype in placeholders:
            candidates = [index for index, path in enumerate(self.inputs)
                          if Path(path.split('\t', 1)[0]).read_bytes() == bits(value, dtype)]
            if len(candidates) != 1:
                raise ValueError(f'expected one runtime binding for the activation in {directory}')
            self.placeholders.append((candidates[0], dtype))

    def __call__(self, directory, *values):
        directory.mkdir(parents=True, exist_ok=True)
        listing = self.inputs.copy()
        for (index, dtype), value in zip(self.placeholders, values, strict=True):
            path = directory / f'input{index}.{dtype}'
            path.write_bytes(bits(value, dtype))
            listing[index] = str(path)
        inputs = directory / 'inputs.txt'
        inputs.write_text('\n'.join(listing) + '\n', encoding='utf-8')
        output = directory / 'output'
        run([self.runner, self.binary, inputs, output, directory / 'pipeline.csv'], directory / 'run.log')
        results = []
        for index, (shape, dtype) in enumerate(self.outputs):
            path = directory / f'output.{index}.bin'
            data = read_bf16(path, shape) if dtype == 'bf16' else np.fromfile(path, dtype='<f4')
            results.append(data.reshape(shape))
        return results


def compile_stage(tools, target, kernel, binary):
    run([tools['compile'], '--input', kernel, '--input-stage', 'kernel',
         '--output', binary, '--target-config', target, '--mxm-execution', 'vector',
         '--projection-rope-overlap', 'off', '--icu-compression', 'raw-macro'],
        binary.with_suffix('.compile.log'))


class GraphStages:
    """Place program boundaries between logical nodes that exceed shared iMEM/QCTL capacity."""

    def __init__(self, graph, outputs, activations, directory, tools, target):
        self.activations = activations
        self.outputs = outputs
        self.nodes = []
        seeds = np.random.default_rng(7201)
        for index, node in enumerate(graph.nodes):
            inputs, placeholders, links = [], [], []
            for value, dtype in node['inputs']:
                origin = next((original for original in activations
                               if isinstance(value, np.ndarray) and value.dtype == original.dtype
                               and np.shares_memory(value, original)), None)
                if isinstance(value, Value) or origin is not None:
                    sample = seeds.normal(0, .1, value.shape).astype(np.float32)
                    placeholders.append((sample, dtype))
                    indices = None
                    if origin is not None:
                        indexes = np.arange(origin.size, dtype=np.int64)
                        offset = value.ctypes.data - origin.ctypes.data
                        index_size = indexes.itemsize
                        indices = np.ndarray(value.shape, indexes.dtype, buffer=indexes,
                            offset=offset // value.itemsize * index_size,
                            strides=tuple(stride // value.itemsize * index_size for stride in value.strides)).copy()
                    links.append((value, origin, indices))
                    inputs.append((sample, dtype))
                else:
                    inputs.append((value, dtype))
            isolated = LogicalGraph()
            finals = isolated.run(node['name'], node['source'], inputs, node['outputs'])
            name = f'{index:02d}-{node["name"]}'
            self.nodes.append((name, Stage(isolated, finals, placeholders, directory / name, tools, target), links))

    def __call__(self, directory, *activations):
        external = {id(placeholder): value for placeholder, value in zip(self.activations, activations, strict=True)}
        produced = []

        def resolve(value, origin=None, indices=None):
            if not isinstance(value, Value):
                return external[id(origin)].ravel()[indices]
            packed = np.empty(value.size, dtype=np.float32)
            for (node, index), indices, positions in value.segments():
                packed[positions] = produced[node][index].ravel()[indices]
            return packed.reshape(value.shape)

        for name, stage, inputs in self.nodes:
            produced.append(stage(directory / name, *(resolve(*binding) for binding in inputs)))
        return [resolve(value) for value in self.outputs]


class GdnInputGraph(LogicalGraph):
    def project(self, name, value, weight, scale):
        columns = weight.shape[0]
        if columns < WIDTH:
            weight = np.pad(weight, ((0, WIDTH - columns), (0, 0)))
        return super().project(name, value, weight, scale)[:, :columns]

    def conv(self, qkv, weight):
        channels_per_image = 128
        conv = super().conv
        return Value.concatenate([conv(qkv[:, start:start + channels_per_image],
                                       weight[start:start + channels_per_image])
                                  for start in range(0, qkv.shape[-1], channels_per_image)], axis=1)


class DecodeGraph(GdnInputGraph):
    def project(self, name, value, weight, scale):
        if value.shape[0] == 1 and weight.shape[0] <= 64:
            # The paged single-output-tile MXM schedule can issue Compute
            # before its activation streams arrive. Reuse the known-good
            # 32-row schedule and consume only the first row.
            return super().project(name, value.repeat(ROWS, axis=0), weight, scale)[:1]
        return super().project(name, value, weight, scale)


def add(graph, lhs, rhs):
    return graph.vector_tiles('residual', [(lhs, 'bf16'), (rhs, 'bf16')],
                              lambda vec: vec.add(0, 1, kind='add', dtype='bf16'))


def linear_weights(layer, config):
    c = Qwen35DeltaConfig.from_hf(config.to_dict())
    mixer = layer.linear_attn
    # Qwen3-Next interleaves Q/K/V/Z and B/A by key head. Split immutable
    # checkpoint rows into the projections expected by the shared GDN graph.
    qkvz = array(mixer.in_proj_qkvz.weight).reshape(c.num_key_heads, -1, WIDTH)
    value_group = c.value_width // c.num_key_heads
    q, k, v, z = np.split(qkvz, [c.key_head_dim, 2 * c.key_head_dim,
                                2 * c.key_head_dim + value_group], axis=1)
    ba = array(mixer.in_proj_ba.weight).reshape(c.num_key_heads, -1, WIDTH)
    b, a = np.split(ba, 2, axis=1)
    matrices = dict(in_proj_qkv=np.concatenate([item.reshape(-1, WIDTH) for item in (q, k, v)]),
                    in_proj_z=z.reshape(-1, WIDTH), in_proj_b=b.reshape(-1, WIDTH),
                    in_proj_a=a.reshape(-1, WIDTH), out_proj=array(mixer.out_proj.weight))
    packed, scales = {}, {}
    for name, value in matrices.items():
        packed[name], scales[name] = quantize_matrix(value)
    weights = Qwen35DeltaWeights(**matrices, conv1d=array(mixer.conv1d.weight).squeeze(1),
                                 dt_bias=array(mixer.dt_bias), a_log=array(mixer.A_log),
                                 delta_norm=array(mixer.norm.weight), input_norm=array(layer.input_layernorm.weight),
                                 post_attention_norm=array(layer.post_attention_layernorm.weight),
                                 gate_proj=None, up_proj=None, down_proj=None)
    return weights, packed, scales, c


class LinearStage:
    def __init__(self, activation, layer, config, directory, tools, target, rng):
        weights, packed, scales, cfg = linear_weights(layer, config)
        self.runner = tools['gdn']
        self.head_dim = cfg.key_head_dim
        self.head_count = cfg.num_value_heads
        graph = GdnInputGraph()
        inputs, z, _ = graph.attention_inputs(activation, weights, packed, scales, cfg)
        self.front = GraphStages(graph, [*inputs, z, graph.attention_stages['qkv']],
                                 [activation], directory / 'front', tools, target)

        placeholders = [bf16(rng.normal(0, .1, (ROWS, cfg.value_width)).astype(np.float32)) for _ in range(2)]
        graph = LogicalGraph()
        attention = graph.attention_output(*placeholders, weights, packed, scales, cfg)
        residual = add(graph, activation, attention)
        norm = graph.norm('post_norm', residual, 1 + array(layer.post_attention_layernorm.weight), cfg.rms_norm_eps)
        self.back = GraphStages(graph, [residual, norm], [activation, *placeholders], directory / 'back', tools, target)

    def __call__(self, directory, activation, *, prefill_tokens=None):
        q, k, v, decay, beta, z, qkv = self.front(directory / 'front', activation)
        if prefill_tokens is not None:
            decay[prefill_tokens:] = 1
            beta[prefill_tokens:] = 0
        # Run the existing head-local native chunkwise epochs. The native harness
        # runs each epoch against resident CModel SRAM and takes no oracle values.
        def run_head(head):
            work = directory / f'head{head}'
            work.mkdir(parents=True, exist_ok=True)
            block = slice(head * self.head_dim, (head + 1) * self.head_dim)
            operands = dict(q=q[:, block], k=k[:, block], v=v[:, block],
                            alpha=decay[:, head], beta=beta[:, head],
                            state=np.zeros((self.head_dim, self.head_dim), dtype=np.float32))
            for name, value in operands.items():
                value.astype('<f4').tofile(work / f'{name}.bin')
            run([self.runner, work, work / 'native', ROWS, '--no-trace'], work / 'run.log')
            return np.fromfile(work / 'native' / 'output.bin', dtype='<f4').reshape(ROWS, self.head_dim)

        with ThreadPoolExecutor(max_workers=self.head_count) as pool:
            core = list(pool.map(run_head, range(self.head_count)))
        result = self.back(directory / 'back', activation, np.concatenate(core, axis=1), z)
        if prefill_tokens is None:
            return result
        history = qkv[max(0, prefill_tokens-3):prefill_tokens].copy()
        state = np.concatenate([np.fromfile(directory / f'head{head}' / 'native' / 'state.bin', dtype='<f4')
                                .reshape(self.head_dim, self.head_dim) for head in range(self.head_count)])
        return result, (history, state)


def rope(graph, name, value, heads, head_dim, fraction, theta, position=0, swapped=None):
    rows = value.shape[0]
    half = int(head_dim * fraction) // 2
    angle = np.arange(position, position+rows, dtype=np.float32)[:, None] / theta**(np.arange(half, dtype=np.float32) / half)
    cos = np.ones((rows, heads, head_dim), dtype=np.float32)
    sin = np.zeros_like(cos)
    cos[..., :half] = cos[..., half:2*half] = np.cos(angle)[:, None, :]
    sin[..., half:2*half] = np.sin(angle)[:, None, :]
    sin[..., :half] = -sin[..., half:2*half]
    if swapped is None:
        x = value.reshape(rows, heads, head_dim)
        swapped = Value.concatenate([x[..., half:2*half], x[..., :half], x[..., 2*half:]], axis=2)
    inputs = [(value, 'bf16'), (swapped.reshape(value.shape), 'bf16'),
              (cos.reshape(value.shape), 'bf16'), (sin.reshape(value.shape), 'bf16')]
    return graph.vector_tiles(name, inputs, lambda v: v.add(v.add(0, 2), v.add(1, 3), kind='add', dtype='bf16'))


def reduce_keys(graph, value, kind):
    while value.shape[0] > 1:
        inputs = [(value[::2], 'bf16'), (value[1::2], 'bf16')]
        value = graph.vector_tiles(f'{kind}_{value.shape[0]}', inputs,
                                   lambda v: v.add(0, 1, kind=kind, dtype='bf16'))
    return value.repeat(ROWS, axis=0)


def causal_softmax(graph, scores, head_dim, mask=None):
    # Rows are keys and VXM lanes are queries. All queries have at least one
    # valid key. The masked logits underflow to zero in the device Exp.
    if mask is None:
        mask = np.where(np.tril(np.ones((ROWS, ROWS), dtype=bool), -1), -128.0, 0.0).astype(np.float32)
    scaled = graph.vector_tiles('masked_scores', [(scores, 'bf16'), (mask, 'bf16')],
        lambda v: v.add(v.add(0, immediate=head_dim**-.5), 1, kind='add', dtype='bf16'))
    maxima = reduce_keys(graph, scaled, 'max')
    exp = graph.vector_tiles('softmax_exp', [(scaled, 'bf16'), (maxima, 'bf16')],
        lambda v: v.add(v.add(0, 1, kind='subtract'), kind='exp', immediate=0, dtype='bf16'))
    sums = reduce_keys(graph, exp, 'add')
    return graph.vector_tiles('softmax_divide', [(exp, 'bf16'), (sums, 'bf16')],
        lambda v: v.add(0, v.add(1, kind='reciprocal', immediate=0), dtype='bf16'))


class DecodeHeadNorm:
    """Send active heads through the compiler's complete RMSNorm tile."""

    def __init__(self, name, gamma, epsilon, rng, directory, tools, target):
        self.dim = len(gamma)
        placeholder = bf16(rng.normal(0, .1, (ROWS, self.dim)).astype(np.float32))
        graph = LogicalGraph()
        out = graph.norm(name, placeholder, gamma, epsilon)
        self.stage = Stage(graph, [out], [(placeholder, 'bf16')], directory, tools, target)

    def __call__(self, directory, value):
        heads = value.reshape(-1, self.dim)
        padded = np.pad(heads, ((0, ROWS-len(heads)), (0, 0)))
        result, = self.stage(directory, padded)
        return result[:len(heads)].reshape(value.shape)


class FullAttentionStage:
    def __init__(self, activation, layer, config, directory, tools, target, rng, *, position=None):
        self.runner = tools['gdn']
        self.position = position
        self.head_dim = config.head_dim
        self.heads = config.num_attention_heads
        self.kv_group = self.heads // config.num_key_value_heads
        attn = layer.self_attn
        names = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm')
        weights = {f'self_attn.{name}': array(getattr(attn, name).weight) for name in names}
        packed, scales, _ = quantize(weights, config.to_dict())
        graph = DecodeGraph() if position is not None else LogicalGraph()
        n = graph.norm('input_norm', activation, 1 + array(layer.input_layernorm.weight), config.rms_norm_eps)
        q, k, v, gate = [graph.project(name, n, packed[name], scales[name])
                         for name in ('query', 'key', 'value', 'attention_gate')]
        fractions = (config.partial_rotary_factor, config.rope_theta)
        self.rotary_half = int(self.head_dim * fractions[0]) // 2
        if position is not None:
            self.front = GraphStages(graph, [q, k, v, gate], [activation], directory / 'front', tools, target)
            self.q_norm = DecodeHeadNorm('query_norm', 1 + weights['self_attn.q_norm'], config.rms_norm_eps,
                                         rng, directory/'q_norm', tools, target)
            self.k_norm = DecodeHeadNorm('key_norm', 1 + weights['self_attn.k_norm'], config.rms_norm_eps,
                                         rng, directory/'k_norm', tools, target)
            graph = LogicalGraph()
            raw_q, swap_q, raw_k, swap_k = [bf16(rng.normal(0, .1, value.shape).astype(np.float32))
                                          for value in (q,q,k,k)]
            q = rope(graph, 'query_rope', raw_q, self.heads, self.head_dim, *fractions, position=position, swapped=swap_q)
            k = rope(graph, 'key_rope', raw_k, config.num_key_value_heads, self.head_dim, *fractions,
                     position=position, swapped=swap_k)
            self.decode_rope = GraphStages(graph, [q, k], [raw_q, swap_q, raw_k, swap_k], directory/'rope', tools, target)
        else:
            q = graph.norm('query_norm', q.reshape(-1, self.head_dim), 1 + weights['self_attn.q_norm'],
                       config.rms_norm_eps).reshape(q.shape)
            k = graph.norm('key_norm', k.reshape(-1, self.head_dim), 1 + weights['self_attn.k_norm'],
                       config.rms_norm_eps).reshape(k.shape)
            q = rope(graph, 'query_rope', q, self.heads, self.head_dim, *fractions)
            k = rope(graph, 'key_rope', k, config.num_key_value_heads, self.head_dim, *fractions)
            self.front = GraphStages(graph, [q, k, v, gate], [activation], directory / 'front', tools, target)

        scores = bf16(rng.normal(0, .1, (ROWS, ROWS)).astype(np.float32))
        graph = LogicalGraph()
        mask = None
        if position is not None:
            mask = np.zeros((ROWS, ROWS), dtype=np.float32)
            mask[position+1:] = -128
        probability = causal_softmax(graph, scores, self.head_dim, mask)
        self.softmax = GraphStages(graph, [probability], [scores], directory / 'softmax', tools, target)

        context_input, gate_input = [bf16(rng.normal(0, .1, (activation.shape[0], self.heads*self.head_dim)).astype(np.float32))
                                     for _ in range(2)]
        graph = DecodeGraph() if position is not None else LogicalGraph()
        gated = graph.vector_tiles('attention_output_gate', [(context_input, 'bf16'), (gate_input, 'bf16')],
                                   lambda v: v.add(0, v.sigmoid(1), dtype='bf16'))
        projected = graph.project('attention_output', gated, packed['output'], scales['output'])
        residual = add(graph, activation, projected)
        norm = graph.norm('post_norm', residual, 1 + array(layer.post_attention_layernorm.weight), config.rms_norm_eps)
        self.back = GraphStages(graph, [residual, norm], [activation, context_input, gate_input],
                                directory / 'back', tools, target)

    def product(self, directory, lhs, rhs):
        directory.mkdir(parents=True, exist_ok=True)
        lhs.astype('<f4').tofile(directory / 'lhs.bin')
        rhs.astype('<f4').tofile(directory / 'rhs.bin')
        run([self.runner, directory, directory / 'native', '--product', lhs.shape[1], rhs.shape[1], lhs.shape[0]],
            directory / 'run.log')
        return np.fromfile(directory / 'native' / 'output.bin', dtype='<f4').reshape(lhs.shape[0], rhs.shape[1])

    def __call__(self, directory, activation, *, prefill_tokens=None, cache=None):
        q, k, v, gate = self.front(directory / 'front', activation)
        if self.position is not None:
            if cache is None or any(len(entry) != self.position for entry in cache):
                raise ValueError('KV cache length must match the query position')
            q, k = self.q_norm(directory/'q_norm', q), self.k_norm(directory/'k_norm', k)
            half = self.rotary_half

            def swap(value):
                x = value.reshape(1, -1, self.head_dim)
                return np.concatenate((x[..., half:2*half], x[..., :half], x[..., 2*half:]), axis=2).reshape(value.shape)

            q, k = self.decode_rope(directory/'rope', q, swap(q), k, swap(k))
            cache = tuple(np.concatenate((past, current)) for past, current in zip(cache, (k, v), strict=True))
            k, v = (np.pad(entry, ((0, ROWS-len(entry)), (0, 0))) for entry in cache)
        elif prefill_tokens is not None:
            cache = (k[:prefill_tokens].copy(), v[:prefill_tokens].copy())

        def head_columns(head):
            return slice(head * self.head_dim, (head + 1) * self.head_dim)

        def run_head(head):
            work = directory / f'head{head}'
            kv = head_columns(head // self.kv_group)
            if self.position is not None:
                scores = self.product(work / 'qk', q[:, head_columns(head)], k[:, kv].T)
                probability, = self.softmax(work / 'softmax', np.pad(scores.T, ((0,0),(0,ROWS-1))))
                return self.product(work / 'pv', probability[:, :1].T, v[:, kv])
            scores = self.product(work / 'qk', k[:, kv], q[:, head_columns(head)].T)
            probability, = self.softmax(work / 'softmax', scores)
            return self.product(work / 'pv', probability.T, v[:, kv])

        with ThreadPoolExecutor(max_workers=self.heads) as pool:
            context = np.concatenate(list(pool.map(run_head, range(self.heads))), axis=1)
        result = self.back(directory / 'back', activation, context, gate)
        return (result, cache) if cache is not None else result


def moe_kernel(module, hidden):
    if not isinstance(module.experts, torch.nn.ModuleList):
        return recognize_moe(module, hidden)
    # Older Transformers saves the same matrices as individual Linear layers.
    def gate_up(expert):
        return torch.cat((expert.gate_proj.weight, expert.up_proj.weight))

    shared = module.shared_expert
    operands = (hidden.flatten(0, 1), module.gate.weight,
                torch.stack([gate_up(expert) for expert in module.experts]),
                torch.stack([expert.down_proj.weight for expert in module.experts]),
                gate_up(shared), shared.down_proj.weight, module.shared_expert_gate.weight)
    return MoeKernel(RoutingPolicy(module.top_k, 'softmax', normalize=module.norm_topk_prob,
                                   shared_expert='sigmoid'), tuple(x.detach().contiguous() for x in operands))


class MoeStage:
    def __init__(self, module, placeholder, directory, tools):
        self.runner = tools['moe']
        directory.mkdir(parents=True, exist_ok=True)
        kernel = directory / 'kernel.mlir'
        self.binary = directory / 'stage.ftlpu'
        weights = moe_kernel(module, tensor(placeholder)[None, ...])
        weights.write(kernel)
        # The resident expert template uses the compiler's configured LPU32 target.
        run([tools['compile'], '--input', kernel, '--input-stage', 'kernel', '--output', self.binary],
            self.binary.with_suffix('.compile.log'))
        operand_path = directory / 'operands.bf16'
        write_qwen3_next_operands(weights, operand_path)
        self.shape = placeholder.shape
        self.weights = operand_path.read_bytes()[placeholder.size * 2:]

    def __call__(self, directory, hidden):
        directory.mkdir(parents=True, exist_ok=True)
        operands = directory / 'operands.bf16'
        operands.write_bytes(bits(hidden) + self.weights)
        run([self.runner, self.binary, operands, directory], directory / 'run.log')
        return read_bf16(directory / 'output.bf16', self.shape)


def host_attention(model, layer, activation):
    hidden = tensor(activation)[None, ...]
    normalized = layer.input_layernorm(hidden)
    if hasattr(layer, 'linear_attn'):
        mixed = layer.linear_attn(hidden_states=normalized)
    else:
        positions = torch.arange(ROWS)[None, :]
        rope = model.model.rotary_emb(normalized, positions)
        mask = torch.zeros((ROWS, ROWS), dtype=hidden.dtype)
        mask.masked_fill_(torch.ones_like(mask, dtype=torch.bool).triu(1), torch.finfo(hidden.dtype).min)
        mixed, _ = layer.self_attn(hidden_states=normalized, position_embeddings=rope,
                                  attention_mask=mask[None, None, ...])
    residual = hidden + mixed
    return array(residual[0]), array(layer.post_attention_layernorm(residual)[0])


def error_metrics(actual, reference):
    actual, reference = actual.astype(np.float64).ravel(), reference.astype(np.float64).ravel()
    norm = np.linalg.norm(reference)
    actual_norm = np.linalg.norm(actual)
    if not np.isfinite(norm) or not np.isfinite(actual_norm) or not norm or not actual_norm:
        raise AssertionError('non-finite or zero tensor norm during HF comparison')
    return dict(relative_l2=float(np.linalg.norm(actual - reference) / norm),
                cosine=float(actual @ reference / (norm * actual_norm)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--target-config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path,
                        help='Reuse a checkpoint from an earlier mini-model run')
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument('--host-attention', action='store_true',
                            help='Integration diagnostic with HF attention and CModel MoE')
    diagnostic.add_argument('--host-full-attention', action='store_true',
                            help='Use HF only for full attention; run Gated DeltaNet on CModel')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.json').unlink(missing_ok=True)
    build = args.build.resolve()
    suffix = '.exe' if os.name == 'nt' else ''
    tools = {name: build / (path + suffix) for name, path in
             dict(graph='compiler/ftlpu-graph-compile', compile='compiler/ftlpu-compile',
                  runner='runtime/compiled_stage_file_runner', moe='runtime/ftlpu-moe-run',
                  gdn='runtime/gdn_native_chunkwise_test').items()}
    target = args.target_config.resolve()
    torch.manual_seed(13027)
    torch.set_num_threads(2)
    config = Qwen3NextConfig(vocab_size=64, hidden_size=WIDTH, intermediate_size=WIDTH,
                            num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                            head_dim=128, partial_rotary_factor=0.25, max_position_embeddings=128,
                            linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=128,
                            linear_value_head_dim=128, linear_conv_kernel_dim=4, decoder_sparse_step=1,
                            num_experts=8, num_experts_per_tok=2, moe_intermediate_size=WIDTH,
                            shared_expert_intermediate_size=WIDTH, initializer_range=0.04,
                            layer_types=['linear_attention'] * 3 + ['full_attention'],
                            attn_implementation='eager')
    if args.checkpoint:
        model = Qwen3NextForCausalLM.from_pretrained(args.checkpoint, attn_implementation='eager')
        config = model.config
        if (config.hidden_size != WIDTH or config.head_dim != 128
                or config.layer_types != ['linear_attention'] * 3 + ['full_attention']):
            raise ValueError('checkpoint is not the four-layer Qwen3-Next fixture')
    else:
        model = Qwen3NextForCausalLM(config)
    model.eval().to(torch.bfloat16)
    model.save_pretrained(output)
    rng = np.random.default_rng(9308)
    activation, other = [bf16(rng.normal(0, .1, (ROWS, WIDTH)).astype(np.float32)) for _ in range(2)]
    stage_dir = output / 'programs'
    layers = []
    with torch.inference_mode():
        for i, layer in enumerate(model.model.layers):
            print(f'Compiling decoder layer {i} ({config.layer_types[i]})', flush=True)
            directory = stage_dir / f'layer{i}'
            full = config.layer_types[i] == 'full_attention'
            moe = MoeStage(layer.mlp, activation, directory / 'moe', tools)
            if args.host_attention or (full and args.host_full_attention):
                attention = None
            elif full:
                attention = FullAttentionStage(activation, layer, config, directory / 'attention', tools, target, rng)
            else:
                attention = LinearStage(activation, layer, config, directory / 'attention', tools, target, rng)
            layers.append((attention, moe))
        graph = LogicalGraph()
        residual = add(graph, activation, other)
        add_residual = Stage(graph, [residual], [(activation, 'bf16'), (other, 'bf16')], stage_dir / 'residual', tools, target)
        graph = LogicalGraph()
        normalized = graph.norm('final_norm', activation, 1 + array(model.model.norm.weight), config.rms_norm_eps)
        weight, scale = quantize_matrix(array(model.lm_head.weight))
        logits = graph.project('lm_head', normalized, weight, scale)
        head = Stage(graph, [logits], [(activation, 'bf16')], stage_dir / 'head', tools, target)
        prompt = [1, 7, 9, 13, 4, 2, 11, 5]
        reports = []
        for step in range(2):
            print(f'Running decoder step {step}, prefix length {len(prompt)}', flush=True)
            work = output / f'step{step}'
            ids = torch.tensor([prompt], dtype=torch.long)
            x = np.zeros((ROWS, WIDTH), dtype=np.float32)
            x[:len(prompt)] = array(model.model.embed_tokens(ids)[0])
            reference = model(ids, use_cache=False, output_hidden_states=True)
            layer_reports = []
            for i, (attention, moe) in enumerate(layers):
                directory = work / f'layer{i}'
                if attention is None:
                    residual, norm = host_attention(model, model.model.layers[i], x)
                else:
                    residual, norm = attention(directory / 'attention', x)
                moe_y = moe(directory / 'moe', norm)
                x, = add_residual(directory / 'residual', residual, moe_y)
                metric = error_metrics(x[:len(prompt)], array(reference.hidden_states[i + 1][0])) if i < 3 else {}
                with (directory / 'moe' / 'selected.csv').open(newline='', encoding='utf-8') as stream:
                    selected = np.array([int(row['expert']) for row in csv.DictReader(stream)]).reshape(ROWS, -1)
                device_input = tensor(norm[:len(prompt)])
                router = model.model.layers[i].mlp.gate
                expected = torch.nn.functional.linear(device_input.float(), router.weight.float()).numpy()
                order = np.argsort(-expected, axis=-1, kind='stable')[:, :config.num_experts_per_tok]
                np.testing.assert_array_equal(selected[:len(prompt)], order)
                layer_reports.append(dict(layer=i, routing_matches=int(order.size), **metric))
                print(f'  layer {i}: {layer_reports[-1]}', flush=True)
                if metric and (metric['relative_l2'] > 0.08 or metric['cosine'] < 0.995):
                    raise AssertionError(f'decoder layer {i} mismatch: {metric}')
            y, = head(work / 'head', x)
            expected = array(reference.logits[0])
            actual = y[:len(prompt)]
            metric = error_metrics(actual, expected)
            metric['max_abs'] = float(np.max(np.abs(actual - expected)))
            metric['last_token_relative_l2'] = error_metrics(actual[-1], expected[-1])['relative_l2']
            np.savez(work / 'logits.npz', cmodel=actual, hf=expected)
            chosen = int(actual[-1].argmax())
            reference_token = int(expected[-1].argmax())
            if metric['relative_l2'] > 0.08 or metric['cosine'] < 0.995 or chosen != reference_token:
                raise AssertionError(f'logits mismatch: {metric}, next token {chosen} vs {reference_token}')
            reports.append(dict(prefix=prompt.copy(), generated_token=chosen, reference_token=reference_token,
                                logits=metric, layers=layer_reports))
            prompt.append(chosen)
    report = dict(status='passed', parameters=sum(x.numel() for x in model.parameters()),
                  layers=config.layer_types, hidden_size=WIDTH, experts=config.num_experts,
                  top_k=config.num_experts_per_tok, decode_mode='causal prefix replay',
                  device_attention=not (args.host_attention or args.host_full_attention),
                  attention_backend={
                      'linear_attention': 'transformers CPU' if args.host_attention else 'CModel',
                      'full_attention': 'transformers CPU' if args.host_attention or args.host_full_attention else 'CModel',
                  },
                  moe_backend='CModel', lm_head_backend='CModel', steps=reports)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
