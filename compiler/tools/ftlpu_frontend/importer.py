"""One static ExportedProgram importer for live graphs and trusted PT2 archives."""
import operator

import torch

from .bundle import capture_signature
from .kernel import Bindings, KernelBuilder, KernelModule
from .ops import Operators, spec_of
from .patterns.local import regions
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
    if len(users) == 6 and len(outputs) == 2:
        from .patterns.recurrence import gated_delta_region
        return gated_delta_region(builder, users, outputs, lambda live: check_coverage(ep, live))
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
            if kind == "rms_norm":
                return self.norm(node.name, self.values[c["x"]], self.values[c["weight"]],
                                 c["epsilon"], spec)
            # Preserve both rounding boundaries. Physical fusion belongs to Plan.
            if kind == "packed_swiglu":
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

    def lower_graph(self, outputs):
        nodes = list(self.program.graph.nodes)
        live = set(outputs)
        for node in reversed(nodes):
            if node in live:
                live.update(node.all_input_nodes)
        # Export may unpack every chunk even when only one result is used.
        # Keep those pure projections in validation, but emit only live slices.
        for node in nodes:
            if node in live and node.target == torch.ops.aten.chunk.default:
                live.update(u for u in node.users if u.target == operator.getitem and not u.users)
        check_coverage(self.program, live)
        roots, internal = regions(nodes)
        projections, weights = block_linear.regions(nodes, self.builder.bindings)
        internal.update(weights)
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
                if node.target == torch.ops.aten.chunk.default:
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
