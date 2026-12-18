"""Export and verify the BF16 Gate/Up and SwiGLU template for routed MoE."""

import argparse
from pathlib import Path
import re

import triton
import triton.language as tl
from triton._C.libtriton import ir, passes
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, make_backend

from import_triton_w8a16 import evaluate, require, write_manifest


@triton.jit
def expert(a, gate, up, hidden, ROWS: tl.constexpr, H: tl.constexpr, F: tl.constexpr):
    r = tl.arange(0, 16)
    c = tl.program_id(0) * 32 + tl.arange(0, 32)
    g = tl.full((16, 32), 0, tl.float32)
    u = tl.full((16, 32), 0, tl.float32)
    for start in tl.static_range(0, H, 32):
        k = start + tl.arange(0, 32)
        x = tl.load(a + r[:, None] * H + k[None, :], r[:, None] < ROWS, 0)
        w = k[:, None] * F + c[None, :]
        g = tl.dot(x, tl.load(gate + w), g)
        u = tl.dot(x, tl.load(up + w), u)
    g = g.to(tl.bfloat16).to(tl.float32)
    u = u.to(tl.bfloat16).to(tl.float32)
    y = ((1.0 / (1.0 + tl.exp(-g))) * g) * u
    tl.store(hidden + r[:, None] * F + c[None, :], y.to(tl.bfloat16), r[:, None] < ROWS)


def export_ttir(path, rows, h=32, f=32):
    target = GPUTarget("cuda", 80, 32)
    backend = make_backend(target)
    options = backend.parse_options({"enable_fp_fusion": False})
    context = ir.context()
    ir.load_dialects(context)
    signature = dict.fromkeys(("a", "gate", "up", "hidden"), "*bf16")
    signature.update(dict.fromkeys(("ROWS", "H", "F"), "constexpr"))
    source = ASTSource(expert, signature, constexprs={"ROWS": rows, "H": h, "F": f})
    module = source.make_ir(target, options, backend.get_codegen_implementation(options),
                            backend.get_module_map(), context)
    manager = ir.pass_manager(context)
    passes.common.add_canonicalizer(manager)
    passes.common.add_cse(manager)
    manager.run(module, "ftlpu_expert_canonicalize")
    path.write_text(module.str_nodebug() + "\n", encoding="utf-8")


def verify_ttir(path, rows, h=32, f=32):
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    require(module.verify(), "invalid expert TTIR")
    function = module.get_function(module.get_entry_func_name())
    require(module.get_function_signature(function) == ["*bf16"] * 4, "expected BF16 buffers")
    operations = []
    module.walk(operations.append)
    names = [op.get_name() for op in operations]
    require(names.count("tt.func") == names.count("tt.return") == names.count("tt.store") == 1
            and names.count("tt.dot") == 2 * (h // 32) and names.count("tt.get_program_id") == 1,
            "expected one complete Gate/Up expert tile")
    floats = iter(re.findall(r"arith\.constant dense<([-+0-9.eE]+)> : tensor<[^\n]+x(?:bf16|f32)>",
                             module.str_nodebug()))
    constants = {}
    for op in operations:
        if op.get_name() == "arith.constant":
            value = op.get_constant_value()
            constants[op.get_result(0).id()] = float(next(floats)) if value is None else value
    for panel in range(f // 32):
        observed, _ = evaluate(function, operations, constants, panel, None, 16, f, h, 32, 2,
                               bf16_weights=True)
        require(observed == rows, "rows mask did not match the expert task")


class ExpertTile:
    def __init__(self, gate_direct, reuse_gate_weight, retime_gate_reuse, h=32, f=32):
        self.h, self.f = h, f
        self.gate_direct = gate_direct
        self.reuse_gate_weight = reuse_gate_weight
        self.retime_gate_reuse = retime_gate_reuse

    def descriptor(self):
        entry = dict(kind="bf16_moe_gate_up_swiglu", h=self.h, f=self.f,
                     valid_rows=list(range(1, 5)) if self.reuse_gate_weight else [1, 2],
                     bindings=["activation", "gate_weight", "up_weight", "swiglu"],
                     gate_direct=self.gate_direct, reuse_gate_weight=self.reuse_gate_weight)
        if self.retime_gate_reuse:
            entry["retime_gate_reuse"] = True
        return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gate-direct", action="store_true")
    parser.add_argument("--reuse-gate-weight", action="store_true")
    parser.add_argument("--retime-gate-reuse", action="store_true")
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--intermediate", type=int, default=32)
    args = parser.parse_args()
    if any(x <= 0 or x % 32 for x in (args.hidden, args.intermediate)):
        parser.error("expert dimensions must be positive multiples of 32")
    if args.retime_gate_reuse and not (args.gate_direct and args.reuse_gate_weight):
        parser.error("--retime-gate-reuse requires --gate-direct and --reuse-gate-weight")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tile = ExpertTile(args.gate_direct, args.reuse_gate_weight, args.retime_gate_reuse,
                      args.hidden, args.intermediate)
    for rows in tile.descriptor()["valid_rows"]:
        ttir = args.output_dir / f"expert-rows{rows}.ttir"
        export_ttir(ttir, rows, tile.h, tile.f)
        verify_ttir(ttir, rows, tile.h, tile.f)
    write_manifest(args.output_dir / "triton-kernels.json",
                   [tile])
