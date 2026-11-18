"""Import a restricted static W8A16 projection from Triton 3.8 TTIR."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re

import numpy as np
from triton._C.libtriton import ir


@dataclass(frozen=True)
class Projection:
    m: int
    n: int
    k: int
    columns: int
    scale: float
    block_k: int = 32
    up_scale: float | None = None
    block_m: int | None = None

    def descriptor(self):
        record = asdict(self)
        record["block_n"] = record.pop("columns")
        if self.block_m is None:
            record.pop("block_m")
        if self.up_scale is None:
            record.pop("up_scale")
            record.update(kind="w8a16_linear", bindings=["activation", "weight", "output"])
        else:
            record.update(kind="w8a16_gate_up_swiglu",
                          bindings=["activation", "gate_weight", "up_weight", "output"])
        return record


def write_manifest(path, projections):
    manifest = {"format": "ftlpu.triton-kernels.v1",
                "kernels": [p.descriptor() for p in projections]}
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(f"unsupported W8A16 TTIR: {message}")


def tensor_type(value):
    match = re.fullmatch(r"tensor<((?:[1-9][0-9]*x)+)(.+)>", str(value.get_type()))
    require(match is not None, "expected a statically shaped tensor")
    return tuple(map(int, match[1][:-1].split("x"))), match[2]


def import_projection(path, programs, *, row_programs=None):
    require(programs > 0 and (row_programs is None or row_programs > 0), "grid must be positive")
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    require(module.verify(), "failed MLIR verification")
    entry = module.get_entry_func_name()
    require(bool(entry), "missing public kernel")
    function = module.get_function(entry)
    signature = module.get_function_signature(function)
    fused = signature == ["*bf16", "*i8", "*i8", "*bf16"]
    require(fused or signature == ["*bf16", "*i8", "*bf16"],
            "expected BF16 activation, INT8 weight and BF16 output pointers")

    operations = []
    module.walk(operations.append)
    names = [op.get_name() for op in operations]
    require(names.count("tt.func") == names.count("tt.return") == names.count("tt.store") == 1,
            "expected one function with one output store")
    require(function.get_region(0).size() == 1, "expected one straight-line block")
    store = next(op for op in operations if op.get_name() == "tt.store")
    require(store.get_num_operands() in (2, 3), "expected an optional row mask")
    output_shape, output_dtype = tensor_type(store.get_operand(1))
    require(len(output_shape) == 2 and output_dtype == "bf16", "expected a BF16 matrix output")
    rows, columns = output_shape
    require(columns in (64, 128, 256), "expected BLOCK_N of 64, 128, or 256")
    if row_programs is not None:
        require(not fused and rows in (32, 64, 128) and store.get_num_operands() == 2,
                "expected complete M tiles of 32, 64 or 128 rows for Linear")
    n = programs * columns

    # The Triton 3.8 Python API exposes integer but not floating constants.
    float_constants = iter(re.findall(
        r"arith\.constant dense<([-+0-9.eE]+)> : tensor<[^\n]+x(?:bf16|f32)>",
        module.str_nodebug(),
    ))
    constants = {}
    for op in operations:
        if op.get_name() == "arith.constant":
            result = op.get_result(0)
            value = op.get_constant_value()
            if value is None:
                require(tensor_type(result)[1] in ("f32", "bf16"), "expected a splat constant")
                literal = next(float_constants, None)
                require(literal is not None, "missing FP32 splat")
                value = float(literal)
            constants[result.id()] = value
    require(next(float_constants, None) is None, "unmatched FP32 constant")

    dots = [op for op in operations if op.get_name() == "tt.dot"]
    require(bool(dots), "missing dot")
    widths = [tensor_type(op.get_operand(0))[0][1] for op in dots]
    supported_k = (32,) if row_programs is None else (32, 64, 128)
    require(len(set(widths)) == 1 and widths[0] in supported_k, "unsupported K tile width")
    chains = 2 if fused else 1
    require(len(widths) % chains == 0, "incomplete projection chains")
    k = sum(widths) // chains
    # Pointer arithmetic is affine in both IDs in this subset. The four grid
    # corners verify the address maps for every lane without walking the grid.
    checks = [evaluate(function, operations, constants, pid_n, pid_m, rows, n, k, columns, chains)
              for pid_n in sorted({0, programs - 1})
              for pid_m in ([None] if row_programs is None else sorted({0, row_programs - 1}))]
    require(all(item == checks[0] for item in checks), "inconsistent weight scaling or row mask")
    m, scales = checks[0]
    if row_programs is not None:
        m *= row_programs
    require(m == 1 or m % 32 == 0, "expected M=1 or M aligned to 32")
    return Projection(m, n, k, columns, scales[0], widths[0], scales[1] if fused else None,
                      rows if row_programs is not None else None)


def evaluate(function, operations, constants, pid_n, pid_m, m, n, k, columns, chains,
             *, bf16_weights=False):
    values = {function.args(i).id(): (i, np.int64(0)) for i in range(chains + 2)}
    values.update(constants)
    depths = [0] * chains
    scales = [None] * chains
    last_dots = [None] * chains
    cols = pid_n * columns + np.arange(columns)
    rows = (np.arange(m) + (pid_m or 0) * m)[:, None]
    live_rows = None
    activation_rows = []
    activation_tiles = {}

    def mask_rows(mask, shape):
        require(isinstance(mask, np.ndarray) and mask.dtype == np.bool_
                and mask.shape == shape, "invalid row mask")
        count = int(np.sum(mask[:, 0]))
        require(0 < count <= m and np.array_equal(mask, np.broadcast_to(rows < count, shape)),
                "mask must select a nonempty, contiguous prefix of rows")
        return count
    for op in operations:
        name = op.get_name()
        if name in ("arith.constant", "tt.func", "tt.return", "builtin.module"):
            continue
        require(op.get_num_regions() == 0, "nested operations are outside this subset")
        args = [values[op.get_operand(i).id()] for i in range(op.get_num_operands())]
        if name == "tt.get_program_id":
            axis = op.get_int_attr("axis")
            require(axis == 0 or (axis == 1 and pid_m is not None), "unexpected program ID axis")
            result = np.int64(pid_n if axis == 0 else pid_m)
        elif name == "tt.make_range":
            result = np.arange(op.get_int_attr("start"), op.get_int_attr("end"), dtype=np.int64)
        elif name in ("tt.splat", "tt.broadcast", "tt.expand_dims"):
            shape = tensor_type(op.get_result(0))[0]
            x = args[0]
            payload = x[1] if isinstance(x, tuple) else x
            transformed = (np.expand_dims(payload, op.get_int_attr("axis"))
                           if name == "tt.expand_dims" else np.broadcast_to(payload, shape))
            result = (x[0], transformed) if isinstance(x, tuple) else transformed
        elif name in ("arith.addi", "arith.muli"):
            a, b = args
            require(not isinstance(a, tuple) and not isinstance(b, tuple), "expected integer index operands")
            # Products of two nonconstant index expressions are excluded by the
            # splat-multiplier check, so program-dependent offsets stay affine.
            if name == "arith.muli":
                require(any(op.get_operand(i).id() in constants for i in (0, 1)),
                        "index multiplication requires a constant")
                result = a * b
            else:
                result = a + b
            require(np.all((result >= -(2**31)) & (result < 2**31)), "index exceeds signed i32")
        elif name == "arith.cmpi":
            require(op.get_int_attr("predicate") == 2
                    and op.get_operand(1).id() in constants, "expected a static signed row bound")
            result = np.less(*args)
        elif name == "tt.addptr":
            base, offset = args
            result = (base[0], base[1] + offset)
        elif name == "tt.load":
            require(not op.get_bool_attr("isVolatile") and len(args) in (1, 3),
                    "expected a non-volatile load with an optional zero-filled row mask")
            valid_rows = m
            if len(args) == 3:
                require(pid_m is None and args[0][0] == 0 and args[2] == 0,
                        "expected a legacy activation load with masked rows")
                valid_rows = mask_rows(args[1], args[0][1].shape)
            result = ("load", args[0], valid_rows)
        elif name == "arith.sitofp":
            dtype = tensor_type(op.get_result(0))[1]
            require(dtype in ("f32", "bf16") and args[0][0] == "load",
                    "expected INT8 weight conversion to FP32")
            result = ("converted", args[0][1])
            if dtype == "bf16":
                result = ("rounded", ("scaled", args[0][1], 1.0))
        elif name == "arith.mulf":
            lhs, rhs = args
            if isinstance(lhs, float):
                lhs, rhs = rhs, lhs
            if lhs[0] == "converted":
                require(isinstance(rhs, float) and math.isfinite(rhs) and rhs > 0,
                        "expected positive constant weight scale")
                result = ("scaled", lhs[1], rhs)
            elif bf16_weights and lhs[0] == "reciprocal":
                require(rhs[0] == "extended" and lhs[1] is rhs[1],
                        "expected Gate times its reciprocal")
                result = ("silu", rhs[1])
            else:
                require(chains == 2 and lhs[0] == "silu" and rhs[0] == "extended",
                        "expected SiLU(Gate) times Up")
                result = ("swiglu", lhs[1], rhs[1])
        elif name == "arith.extf":
            require(chains == 2 and args[0][0] == "rounded"
                    and args[0][1][0] == "dot", "expected rounded projection")
            result = ("extended", args[0][1])
        elif name == "arith.negf":
            require(chains == 2 and args[0][0] == "extended", "expected negative Gate")
            result = ("negative", args[0][1])
        elif name == "math.exp":
            require(chains == 2 and args[0][0] == "negative", "expected exp(-Gate)")
            result = ("exp", args[0][1])
        elif name == "arith.addf":
            lhs, rhs = args
            if isinstance(rhs, float):
                lhs, rhs = rhs, lhs
            require(chains == 2 and lhs == 1.0 and rhs[0] == "exp", "expected 1 + exp(-Gate)")
            result = ("denominator", rhs[1])
        elif name == "arith.divf":
            numerator, divisor = args
            if bf16_weights:
                require(numerator == 1.0 and divisor[0] == "denominator",
                        "expected reciprocal before multiplication")
                result = ("reciprocal", divisor[1])
            else:
                require(chains == 2 and numerator[0] == "extended" and divisor[0] == "denominator"
                        and numerator[1] is divisor[1], "expected Gate divided by its SiLU denominator")
                result = ("silu", numerator[1])
        elif name == "arith.truncf":
            require(tensor_type(op.get_result(0))[1] == "bf16", "expected BF16 rounding")
            result = ("rounded", args[0])
        elif name == "tt.dot":
            lhs, rhs, acc = args
            require(lhs[0] == "load" and lhs[1][0] == 0, "wrong activation binding")
            activation_rows.append(lhs[2])
            if bf16_weights:
                require(rhs[0] == "load" and rhs[2] == m, "expected a full BF16 weight tile")
                rhs = ("rounded", ("scaled", rhs[1], 1.0))
            require(rhs[0] == "rounded" and rhs[1][0] == "scaled",
                    "wrong weight binding or dequantization")
            chain = rhs[1][1][0] - 1
            require(0 <= chain < chains, "unexpected weight binding")
            same_tile = activation_tiles.setdefault(depths[chain], lhs)
            require(lhs is same_tile, "Gate and Up must share the activation load for each K segment")
            require(acc is last_dots[chain] if last_dots[chain] is not None else acc == 0,
                    "expected an ordered reduction chain from zero for each weight")
            require(tensor_type(op.get_result(0)) == ((m, columns), "f32"),
                    "expected FP32 dot accumulator")
            x_offsets, w_offsets = lhs[1][1], rhs[1][1][1]
            bk = x_offsets.shape[1]
            kk = depths[chain] + np.arange(bk)
            require(np.array_equal(x_offsets, rows * k + kk[None, :])
                    and np.array_equal(w_offsets, kk[:, None] * n + cols[None, :]),
                    "dot does not read the expected contiguous K segment")
            require(scales[chain] is None or scales[chain] == rhs[1][2],
                    "weight scale changed during reduction")
            scales[chain] = rhs[1][2]
            depths[chain] += bk
            result = last_dots[chain] = ("dot", chain, depths[chain])
        elif name == "tt.store":
            (buffer, offsets), data = args[:2]
            require(buffer == chains + 1 and np.array_equal(offsets, rows * n + cols[None, :]),
                    "output writes do not match disjoint row-major tiles")
            require(depths == [k] * chains and data[0] == "rounded",
                    "store must write a fully reduced and rounded result")
            live_rows = m if len(args) == 2 else mask_rows(args[2], offsets.shape)
            require(all(count == live_rows for count in activation_rows),
                    "activation and output masks disagree")
            if chains == 1:
                require(data[1] is last_dots[0], "expected final dot result")
            else:
                require(data[1][0] == "swiglu" and data[1][1] is last_dots[0]
                        and data[1][2] is last_dots[1], "expected final Gate and Up results")
            continue
        else:
            raise ValueError(f"unsupported W8A16 TTIR operation: {name}")
        values[op.get_result(0).id()] = result
    return live_rows, scales


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ttir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--programs", required=True, type=int)
    parser.add_argument("--row-programs", type=int, help="number of programs along the M axis")
    parser.add_argument("--candidate", action="append", nargs=2, default=[],
                        metavar=("TTIR", "PROGRAMS"), help="include another verified candidate")
    args = parser.parse_args()
    try:
        projections = [import_projection(args.ttir, args.programs, row_programs=args.row_programs)]
        for ttir, programs in args.candidate:
            projections.append(import_projection(Path(ttir), int(programs)))
    except (ValueError, RuntimeError, IndexError, TypeError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    write_manifest(args.output, projections)
