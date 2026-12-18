"""Export and verify the restricted BF16 RoPE TTIR used by FTLPU Attention."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import triton
import triton.language as tl
from triton._C.libtriton import ir, passes
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, make_backend

from import_triton_w8a16 import tensor_type, write_manifest


@triton.jit
def rotary(x, bias, cos, sin, out, HEADS: tl.constexpr, DIM: tl.constexpr,
           HEAD_GROUP: tl.constexpr, POSITION_OFFSET: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1) * HEAD_GROUP + tl.arange(0, HEAD_GROUP)
    lane = tl.arange(0, DIM // 2)
    coeff = (token + POSITION_OFFSET) * (DIM // 2) + lane
    c = tl.load(cos + coeff).to(tl.float32)[None, :]
    s = tl.load(sin + coeff).to(tl.float32)[None, :]
    row = head[:, None] * DIM + lane[None, :]
    offset = token * HEADS * DIM + row
    a = tl.load(x + offset).to(tl.float32) + tl.load(bias + row).to(tl.float32)
    b = (tl.load(x + offset + DIM // 2).to(tl.float32)
         + tl.load(bias + row + DIM // 2).to(tl.float32))
    # Match FTLPU's BF16 product boundary before VXM Combine.
    ac = (a * c).to(tl.bfloat16).to(tl.float32)
    bs = (b * s).to(tl.bfloat16).to(tl.float32)
    bc = (b * c).to(tl.bfloat16).to(tl.float32)
    a_sin = (a * s).to(tl.bfloat16).to(tl.float32)
    tl.store(out + offset, (ac - bs).to(tl.bfloat16))
    tl.store(out + offset + DIM // 2, (bc + a_sin).to(tl.bfloat16))


@triton.jit
def rotary_normalized(x, cos, sin, out, HEADS: tl.constexpr, DIM: tl.constexpr,
                      HEAD_GROUP: tl.constexpr, POSITION_OFFSET: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1) * HEAD_GROUP + tl.arange(0, HEAD_GROUP)
    lane = tl.arange(0, DIM // 2)
    coeff = (token + POSITION_OFFSET) * (DIM // 2) + lane
    c = tl.load(cos + coeff).to(tl.float32)[None, :]
    s = tl.load(sin + coeff).to(tl.float32)[None, :]
    offset = token * HEADS * DIM + (head[:, None] * DIM + lane[None, :])
    a = tl.load(x + offset).to(tl.float32)
    b = tl.load(x + offset + DIM // 2).to(tl.float32)
    tl.store(out + offset, (a * c - b * s).to(tl.bfloat16))
    tl.store(out + offset + DIM // 2, (b * c + a * s).to(tl.bfloat16))


@dataclass(frozen=True)
class Rope:
    tokens: int
    heads: int
    head_dim: int
    head_group: int
    position_offset: int
    pair_pipeline: bool = False
    coefficient_reuse: bool = False
    normalized: bool = False

    def descriptor(self):
        if self.normalized:
            return dict(kind="bf16_rope", tokens=self.tokens, heads=self.heads,
                        head_dim=self.head_dim, head_group=self.head_group,
                        position_offset=self.position_offset, pairing="split_half",
                        precision="fp32_product", bindings=["input", "cos", "sin", "output"])
        return dict(kind="bf16_rope", tokens=self.tokens, heads=self.heads,
                    head_dim=self.head_dim, head_group=self.head_group,
                    position_offset=self.position_offset, pairing="split_half",
                    precision="bf16_product", bindings=["input", "bias", "cos", "sin", "output"],
                    pair_pipeline=self.pair_pipeline, coefficient_reuse=self.coefficient_reuse)


def require(condition, message):
    if not condition:
        raise ValueError(f"unsupported RoPE TTIR: {message}")


def validate_shape(shape):
    if shape.normalized:
        require(not shape.pair_pipeline and not shape.coefficient_reuse, "unexpected fused bias options")
    require(shape.tokens == 32 and shape.head_dim == 128 and shape.head_group == 2
            and shape.heads > 0 and shape.heads % shape.head_group == 0
            and shape.position_offset == 0, "expected full 128-wide rotary pairs and seq32 prefill")


def export_ttir(path, shape):
    validate_shape(shape)
    target = GPUTarget("cuda", 80, 32)
    backend = make_backend(target)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    constants = dict(HEADS=shape.heads, DIM=shape.head_dim, HEAD_GROUP=shape.head_group,
                     POSITION_OFFSET=shape.position_offset)
    signature = dict.fromkeys(("x", "bias", "cos", "sin", "out"), "*bf16")
    if shape.normalized:
        del signature["bias"]
    signature.update(dict.fromkeys(constants, "constexpr"))
    source = ASTSource(rotary_normalized if shape.normalized else rotary, signature, constexprs=constants)
    mod = source.make_ir(target, options, backend.get_codegen_implementation(options),
                         backend.get_module_map(), context)
    manager = ir.pass_manager(context)
    passes.common.add_canonicalizer(manager)
    passes.common.add_cse(manager)
    manager.run(mod, "ftlpu_rope_canonicalize")
    path.write_text(mod.str_nodebug() + "\n", encoding="utf-8")


def evaluate(function, operations, token, group, buffers=5):
    values = {function.args(i).id(): (i, 0) for i in range(buffers)}
    stores = []
    for op in operations:
        name = op.get_name()
        if name in ("builtin.module", "tt.func", "tt.return"):
            continue
        require(op.get_num_regions() == 0, "expected straight-line TTIR")
        args = [values[op.get_operand(i).id()] for i in range(op.get_num_operands())]
        if name == "tt.get_program_id":
            axis = op.get_int_attr("axis")
            require(axis in (0, 1), "invalid grid axis")
            result = (token, group)[axis]
        elif name == "arith.constant":
            result = op.get_constant_value()
            require(result is not None, "expected integer constants")
        elif name == "tt.make_range":
            result = np.arange(op.get_int_attr("start"), op.get_int_attr("end"))
        elif name in ("arith.addi", "arith.muli"):
            result = np.add(*args) if name == "arith.addi" else np.multiply(*args)
        elif name in ("tt.splat", "tt.broadcast", "tt.expand_dims"):
            x = args[0]
            axis = op.get_int_attr("axis") if name == "tt.expand_dims" else None
            if isinstance(x, tuple) and isinstance(x[0], str):
                view = axis if axis is not None else tensor_type(op.get_result(0))[0]
                result = (name, view, x)
            else:
                binding, offset = x if isinstance(x, tuple) else (None, x)
                if axis is not None:
                    offset = np.expand_dims(offset, axis)
                result = (binding, offset) if binding is not None else offset
        elif name == "tt.addptr":
            result = (args[0][0], args[0][1] + args[1])
        elif name == "tt.load":
            require(len(args) == 1, "unexpected load mask")
            result = ("load", *args[0])
        elif name in ("arith.extf", "arith.truncf", "arith.addf", "arith.subf", "arith.mulf"):
            result = (name, str(op.get_result(0).get_type()).split("x")[-1].rstrip(">"), *args)
        elif name == "tt.store":
            require(len(args) == 2 and args[0][0] == buffers - 1, "expected an unmasked output store")
            stores.append((args[0][1], args[1]))
            continue
        else:
            raise ValueError(f"unsupported RoPE TTIR operation {name}")
        values[op.get_result(0).id()] = result
    return stores


def matches(actual, expected):
    if isinstance(expected, tuple):
        return (isinstance(actual, tuple) and len(actual) == len(expected)
                and all(matches(a, b) for a, b in zip(actual, expected)))
    if isinstance(expected, np.ndarray):
        return np.array_equal(actual, expected)
    return np.isscalar(actual) and actual == expected


def import_rope(path, shape):
    validate_shape(shape)
    context = ir.context()
    ir.load_dialects(context)
    mod = ir.parse_mlir_module(str(path), context)
    require(mod.verify(), "failed MLIR verification")
    function = mod.get_function(mod.get_entry_func_name())
    buffers = 4 if shape.normalized else 5
    require(mod.get_function_signature(function) == ["*bf16"] * buffers, "expected BF16 buffers")
    operations = []
    mod.walk(operations.append)
    names = [op.get_name() for op in operations]
    require(names.count("tt.func") == names.count("tt.return") == 1
            and names.count("tt.load") == (4 if shape.normalized else 6) and names.count("tt.store") == 2,
            "expected two coefficient reads shared by both heads and two output stores")

    half = shape.head_dim // 2
    lane = np.arange(half)
    load = lambda binding, offset: ("arith.extf", "f32", ("load", binding, offset))
    truncate = lambda value: ("arith.truncf", "bf16", value)
    def product(lhs, rhs):
        if shape.normalized:
            return ("arith.mulf", "f32", lhs, rhs)
        return ("arith.extf", "f32", truncate(("arith.mulf", "f32", lhs, rhs)))

    for token in range(shape.tokens):
        for group in range(shape.heads // shape.head_group):
            heads = group * shape.head_group + np.arange(shape.head_group)
            row = heads[:, None] * shape.head_dim + lane
            offset = token * shape.heads * shape.head_dim + row
            coefficient = (token + shape.position_offset) * half + lane
            a = ("arith.addf", "f32", load(0, offset), load(1, row))
            b = ("arith.addf", "f32", load(0, offset + half), load(1, row + half))
            if shape.normalized:
                a, b = load(0, offset), load(0, offset + half)
            c, s = [("tt.broadcast", (shape.head_group, half),
                     ("tt.expand_dims", 0, load(binding, coefficient))) for binding in (buffers - 3, buffers - 2)]
            lo = truncate(("arith.subf", "f32", product(a, c), product(b, s)))
            hi = truncate(("arith.addf", "f32", product(b, c), product(a, s)))
            require(matches(tuple(evaluate(function, operations, token, group, buffers)),
                            ((offset, lo), (offset + half, hi))),
                    "incorrect position, pairing, bias, rounding or rotation formula")
    return shape


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pair-pipeline", choices=("off", "q", "k", "qk"), default="off")
    parser.add_argument("--coefficient-reuse", choices=("off", "q", "k", "qk"), default="off")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    descriptors = []
    for role, heads in (("q", 12), ("k", 2)):
        shape = Rope(32, heads, 128, 2, 0,
                     pair_pipeline=role in args.pair_pipeline,
                     coefficient_reuse=role in args.coefficient_reuse)
        path = args.output_dir / f"rope-h{heads}.ttir"
        export_ttir(path, shape)
        descriptors.append(import_rope(path, shape))
    write_manifest(args.output_dir / "triton-kernels.json", descriptors)
