"""One static ExportedProgram importer for live graphs and trusted PT2 archives."""
from itertools import chain
import operator

import torch

from .bundle import capture_signature
from .kernel import Bindings, KernelBuilder, KernelModule, tensor_type
from .ops import Operators, spec_of
from .patterns.attention import attention_regions
from .patterns.local import regions
from .patterns.mixing import mixing_regions
from .patterns.recurrence import recurrent_regions
from .patterns import block_linear
from .patterns.matcher import checked_metadata_assert, match
from .patterns.transformer import glm_pattern, moe_pattern


def check_coverage(ep, live):
    # Do not silently discard a mutation or an unfamiliar detached branch.
    for n in ep.graph.nodes:
        if n.op in ("placeholder", "output") or n in live:
            continue
        if checked_metadata_assert(n):
            continue
        raise ValueError(f"unconsumed operation {n.op} {n.target}")


def _model_region(ep, builder, users, outputs):
    """Preserve contracts with a transformed external ABI only for exact whole-graph matches."""
    if len(users) != 1 or len(outputs) != 1:
        return None
    x, output = users[0], outputs[0]
    val = x.meta["val"]
    if (val.ndim == 2 and val.dtype == torch.int64
            and any(n.target == torch.ops.aten.embedding.default for n in ep.graph.nodes)):
        from .adapters.glm4 import lower_glm_full
        result, layers = lower_glm_full(ep, builder, x, output, check_coverage)
        return "glm4_prefill", [result], {"decoder_layers": layers}

    if val.ndim != 3 or output.meta["val"].shape != val.shape or output.meta["val"].dtype != val.dtype:
        return None
    batch, seq, h = val.shape
    if any(str(n.target) == "transformers.grouped_mm_fallback.default" for n in ep.graph.nodes):
        if val.dtype != torch.bfloat16:
            raise ValueError("grouped MoE requires BF16")
        from .adapters.qwen3_next import lower_moe
        c, matched = match(moe_pattern(batch, seq, h), output)
        boundary = "qwen3_next_moe"
    elif batch == 1 and val.dtype == torch.float32 and output.target == torch.ops.aten.add.Tensor:
        try:
            c, matched = match(glm_pattern(seq), output)
        except ValueError:
            return None
        boundary = "glm4_decoder"
    else:
        return None
    if c["input"] is not x:
        raise ValueError("pattern activation must be the user input")
    check_coverage(ep, set(matched.values()))
    if boundary == "qwen3_next_moe":
        result = lower_moe(ep, builder, c, batch, seq, h)
    else:
        from .adapters.glm4 import emit_glm_layer
        arg = builder.arg("x", x, (seq, h), "bf16", "remove singleton batch and cast BF16")
        result = emit_glm_layer(ep, builder, c, seq, h, arg, "")
    return boundary, [result], {}


class ImportContext(Operators):
    def __init__(self, program, attention_precision):
        super().__init__(KernelBuilder(Bindings(program)), attention_precision)
        self.program = program
        self.patterns = []

    def bind(self, node):
        bindings = self.builder.bindings
        source = bindings.placeholders[node]
        val = node.meta["val"]
        spec = spec_of(val)
        data = None
        if source.kind.name != "USER_INPUT":
            data = bindings.tensor(self.program, node, source.kind.name, val.dtype, val.shape)
        name = f"arg{len(self.builder.args)}"
        self.builder.arg(name, node, **spec, transform="identity", value=data)
        self.values[node] = dict(**spec, ssa=name)

    def convert(self, node, spec, region):
        if region is not None:
            kind, c, members = region
            self.patterns.append(dict(kind=kind, root=node.name, nodes=len(members)))
            if kind == "multi_axis_rope":
                attrs = (f'frequencies_per_axis={c["frequencies"]}:i64,'
                         f'theta={c["theta"]:.9e}:f32')
                operands = [self.values[c[key]] for key in ("x", "positions")]
                return self.op(node.name, kind, operands, attrs, **spec)
            if kind == "attention_bshd":
                if self.attention_precision != "bf16_qkp":
                    raise ValueError("BSHD attention requires explicit attention_precision='bf16_qkp'")
                q, k, v = (self.values[c[key]] for key in "qkv")
                return self.attention(node.name, q, k, v, "bf16")
            if kind == "rope":
                _, h, d = spec["shape"]
                attrs = (f'heads={h}:i64,head_dim={d}:i64,theta={c["theta"]:.9e}:f32,'
                         f'rotary_dim={c["width"]}:i64,rotary_offset={d-c["width"]}:i64,'
                         f'interleaved=true,inverse={str(c["inverse"]).lower()},'
                         f'position_offset={c["position"]}:i64,position_stride={c["stride"]}:i64')
                return self.op(node.name, kind, [self.values[c["x"]]], attrs, **spec)
            if kind == "dense_attention":
                _, _, h, d = spec["shape"]
                src = c["sinks"]
                binding = self.builder.bindings
                source = binding.placeholders[src]
                if source.kind.name == "USER_INPUT":
                    raise ValueError("attention sinks must be constant")
                sinks = binding.tensor(self.program, src, source.kind.name, torch.float32, (h,))
                if not torch.isfinite(sinks).all():
                    raise ValueError("nonfinite attention sinks")
                q, k = self.values[c["q"]], self.values[c["k"]]
                values = ", ".join(f"{s:.9e}" for s in sinks.tolist())
                causal = "window" in c or "position" in c
                attrs = (f'scale={d**-.5:.9e}:f32,causal={str(causal).lower()},'
                         f'query_position={c.get("position", 0)}:i64,attention_sinks=array<f32: {values}>')
                if "window" in c:
                    attrs += f',sliding_window={c["window"]}:i64'
                return self.op(node.name, kind, [q, k, k], attrs, **spec)
            if kind in ("hc_pre", "hc_post"):
                keys = ("x", "pre") if kind == "hc_pre" else ("y", "x", "post", "comb")
                return self.op(node.name, kind, [self.values[c[k]] for k in keys], "", **spec)
            if kind == "l2_norm":
                attrs = f'axis=-1:i64,epsilon={c["epsilon"]:.9e}:f32,scale={c.get("scale", 1.):.9e}:f32'
                return self.op(node.name, kind, [self.values[c["x"]]], attrs, **spec)
            if kind in ("rounded_multiply", "rounded_add"):
                op = kind.removeprefix("rounded_")
                return self.op(node.name, "vector_alu", [self.values[c[k]] for k in ("x", "y")],
                               f'kind="{op}",use_immediate=false,immediate=0.0:f32,'
                               'reduce=false,ftlpu.vector_require_fp32', **spec)
            if kind in ("rms_norm", "rounded_rms_norm"):
                return self.norm(node.name, self.values[c["x"]], self.values[c["weight"]],
                                 c["epsilon"], spec)
            # Preserve both rounding boundaries. Physical fusion belongs to Plan.
            if kind in ("packed_swiglu", "swiglu") and "activation" in c:
                gate, up = self.values[c["gate"]], self.values[c["up"]]
                attrs = 'kind="silu",use_immediate=true,immediate=0.0:f32,reduce=false'
                if "silu_algorithm" in c:
                    self.patterns[-1]["silu_algorithm"] = c["silu_algorithm"]
                    attrs += f',ftlpu.silu_algorithm="{c["silu_algorithm"]}"'
                active = self.op(c["activation"].name, "vector_alu", [gate, gate], attrs, **spec)
                return self.op(node.name, "vector_alu", [active, up],
                               'kind="multiply",use_immediate=false,immediate=0.0:f32,'
                               'reduce=false,ftlpu.vector_require_fp32', **spec)
            silu, = members - {node}
            self.values[silu] = self.lower(silu, spec_of(silu.meta["val"]))
        return self.lower(node, spec)

    def emit_region(self, exits, inputs, members, kind, attrs):
        names = [f"v{len(self.builder.lines)}_{i}" for i in range(len(exits))]
        specs = [spec_of(n.meta["val"]) for n in exits]
        self.builder.emit_results(names, kind, [self.values[x]["ssa"] for x in inputs],
                                  [tensor_type(**s) for s in specs], attrs)
        for node, name, spec in zip(exits, names, specs):
            self.values[node] = dict(ssa=name, **spec)
            self.builder.origins[name] = node.name
        self.patterns.append(dict(kind=kind, roots=[n.name for n in exits],
                                  nodes=len(members)))

    def lower_graph(self, outputs):
        nodes = list(self.program.graph.nodes)
        live = set(outputs)
        for node in reversed(nodes):
            if node in live:
                live.update(node.all_input_nodes)
        # Export may unpack every chunk even when only one result is used.
        # Keep those pure projections in validation, but emit only live slices.
        for node in nodes:
            if node in live and node.target in (torch.ops.aten.chunk.default, torch.ops.aten.split.Tensor,
                                             torch.ops.aten.split_with_sizes.default):
                live.update(u for u in node.users if u.target == operator.getitem and not u.users)
        check_coverage(self.program, live)
        multi, internal = {}, set()
        projections, weights = block_linear.regions(nodes, self.builder.bindings)
        internal.update(weights)
        attention = dict(attention_regions(nodes))
        for root, (_, _, members) in attention.items():
            internal.update(members - {root})
        for region in chain(recurrent_regions(nodes), mixing_regions(nodes)):
            exits, _, members, _, _ = region
            if members.intersection(internal | multi.keys()):
                raise ValueError("overlapping multi-output regions")
            multi.update(dict.fromkeys(exits, region))
            internal.update(members.difference(exits))
        roots, local = regions([n for n in nodes if n not in internal and n not in multi])
        roots.update(attention)
        internal.update(local)
        for node in nodes:
            if node in internal or node.op == "output":
                continue
            try:
                if node.op == "placeholder":
                    self.bind(node)
                    continue
                if node.op != "call_function":
                    raise ValueError(f"unsupported FX node {node.op}")
                if checked_metadata_assert(node):
                    continue
                if node in multi:
                    if node not in self.values:
                        self.emit_region(*multi[node])
                    continue
                if node.target in (torch.ops.aten.chunk.default, torch.ops.aten.split.Tensor,
                                             torch.ops.aten.split_with_sizes.default):
                    items = node.meta.get("val")
                    if not isinstance(items, (list, tuple)):
                        raise ValueError("expected a sequence of chunk results")
                    self.values[node] = self.lower(node, [spec_of(v) for v in items])
                    continue
                spec = spec_of(node.meta.get("val"))
                if node in projections:
                    self.values[node] = block_linear.emit(self, node, projections[node], spec)
                    continue
                if self.is_dot_widening(node, spec):
                    self.values[node] = self.values[node.args[0]]
                    continue
                result = self.convert(node, spec, roots.get(node))
                if any(result[k] != v for k, v in spec.items()):
                    raise ValueError(f"Kernel result does not match exported type {spec}")
                self.values[node] = result
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise ValueError(f"{node.name} ({node.target}): {exc}") from exc
        return [self.values[n]["ssa"] for n in outputs]


def import_exported_program(program, *, backend_tool=None, attention_precision=None, state=None):
    """Convert and verify one graph. state maps user placeholder names to output indices."""
    if attention_precision not in (None, "bf16_qkp"):
        raise ValueError("unknown attention precision")
    if any(not isinstance(s.arg, torch.export.graph_signature.TensorArgument)
           for s in (*program.graph_signature.input_specs, *program.graph_signature.output_specs)):
        raise ValueError("only tensor inputs and outputs are supported")
    capture_signature(program)
    ctx = ImportContext(program, attention_precision)
    builder = ctx.builder
    users = [n for n, s in builder.bindings.placeholders.items() if s.kind.name == "USER_INPUT"]
    outputs = next(n for n in program.graph.nodes if n.op == "output").args[0]
    if not outputs or [n.name for n in outputs] != [s.arg.name for s in program.graph_signature.output_specs]:
        raise ValueError("graph_signature disagrees with outputs")
    for node in [*builder.bindings.placeholders, *outputs]:
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or any(type(d) is not int or d <= 0 for d in val.shape):
            raise ValueError(f"{node.name}: expected positive static dimensions")
    with torch.no_grad():
        model = _model_region(program, builder, users, outputs)
        if model is None:
            results = ctx.lower_graph(outputs)
            boundary, metadata = "forward", {"patterns": ctx.patterns, "origins": builder.origins}
        else:
            boundary, results, metadata = model
    descriptions = [dict(kernel_type=builder.types[result], export_shape=list(n.meta["val"].shape),
                         export_dtype=str(n.meta["val"].dtype)) for result, n in zip(results, outputs, strict=True)]
    if state:
        claimed = set()
        for name, i in state.items():
            row = next((r for r in builder.bindings.operands if r["kind"] == "USER_INPUT"
                        and r["sources"][0]["name"] == name), None)
            if (row is None or type(i) is not int or not 0 <= i < len(results) or i in claimed
                    or row["type"] != descriptions[i]["kernel_type"]
                    or row["sources"][0]["shape"] != descriptions[i]["export_shape"]
                    or row["sources"][0]["dtype"] != descriptions[i]["export_dtype"]):
                raise ValueError(f"invalid state edge {name} -> {i}")
            claimed.add(i)
            row["state_output"] = i
            descriptions[i]["state_input"] = row["index"]
    return KernelModule(builder, boundary, results, descriptions, backend_tool, **metadata)
