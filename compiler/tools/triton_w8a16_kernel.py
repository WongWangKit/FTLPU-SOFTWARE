"""Offline Triton code generation for FTLPU W8A16 implementations."""

import argparse
import math
from pathlib import Path

import triton
import triton.language as tl
from triton._C.libtriton import ir, passes
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, make_backend


@triton.jit
def project(a, w, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            BN: tl.constexpr, BK: tl.constexpr, SCALE: tl.constexpr,
            ROWS: tl.constexpr, TILED_M: tl.constexpr):
    rows = tl.arange(0, ROWS)
    if TILED_M:
        rows += tl.program_id(1) * ROWS
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    depth = tl.arange(0, BK)
    acc = tl.full((ROWS, BN), 0, tl.float32)
    for block in tl.static_range(0, K // BK):
        kk = block * BK + depth
        a_ptr = a + rows[:, None] * K + kk[None, :]
        if TILED_M or M == ROWS:
            x = tl.load(a_ptr)
        else:
            x = tl.load(a_ptr, mask=rows[:, None] < M, other=0.0)
        q = tl.load(w + kk[:, None] * N + cols[None, :])
        weight = (q.to(tl.float32) * SCALE).to(tl.bfloat16)
        acc = tl.dot(x, weight, acc)
    out_ptr = out + rows[:, None] * N + cols[None, :]
    if TILED_M or M == ROWS:
        tl.store(out_ptr, acc.to(tl.bfloat16))
    else:
        tl.store(out_ptr, acc.to(tl.bfloat16), mask=rows[:, None] < M)


@triton.jit
def gate_up_swiglu(a, wg, wu, out, M: tl.constexpr, N: tl.constexpr,
                   K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   SCALE: tl.constexpr, ROWS: tl.constexpr, UP_SCALE: tl.constexpr):
    rows = tl.arange(0, ROWS)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    depth = tl.arange(0, BK)
    gate = tl.full((ROWS, BN), 0, tl.float32)
    up = tl.full((ROWS, BN), 0, tl.float32)
    for block in tl.static_range(0, K // BK):
        kk = block * BK + depth
        a_ptr = a + rows[:, None] * K + kk[None, :]
        if M == ROWS:
            x = tl.load(a_ptr)
        else:
            x = tl.load(a_ptr, mask=rows[:, None] < M, other=0.0)
        offsets = kk[:, None] * N + cols[None, :]
        g = (tl.load(wg + offsets).to(tl.float32) * SCALE).to(tl.bfloat16)
        u = (tl.load(wu + offsets).to(tl.float32) * UP_SCALE).to(tl.bfloat16)
        gate = tl.dot(x, g, gate)
        up = tl.dot(x, u, up)
    gate16 = gate.to(tl.bfloat16).to(tl.float32)
    up16 = up.to(tl.bfloat16).to(tl.float32)
    hidden = (gate16 / (1.0 + tl.exp(-gate16))) * up16
    out_ptr = out + rows[:, None] * N + cols[None, :]
    if M == ROWS:
        tl.store(out_ptr, hidden.to(tl.bfloat16))
    else:
        tl.store(out_ptr, hidden.to(tl.bfloat16), mask=rows[:, None] < M)


def export_ttir(path, m, n, k, bn, bk, scale, up_scale=None, *, block_m=None):
    if (m <= 0 or n <= 0 or k <= 0 or (m != 1 and m % 32)
            or bn not in (64, 128, 256) or bk not in (32, 64, 128) or n % bn or k % bk):
        raise ValueError("expected positive aligned M/N/K and complete BLOCK_N/BLOCK_K tiles")
    if block_m is None:
        if bk != 32:
            raise ValueError("BLOCK_K other than 32 requires a tiled Linear")
    elif up_scale is not None or block_m not in (32, 64, 128) or m % block_m:
        raise ValueError("expected Linear with BLOCK_M of 32/64/128 dividing M")
    if not math.isfinite(scale) or scale <= 0 or (
        up_scale is not None and (not math.isfinite(up_scale) or up_scale <= 0)
    ):
        raise ValueError("weight scales must be finite and positive")
    target = GPUTarget("cuda", 80, 32)
    backend = make_backend(target)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    constants = dict(M=m, N=n, K=k, BN=bn, BK=bk, SCALE=scale,
                     ROWS=block_m or max(32, triton.next_power_of_2(m)))
    if up_scale is None:
        kernel = project
        signature = dict(a="*bf16", w="*i8", out="*bf16")
        constants["TILED_M"] = block_m is not None
    else:
        kernel = gate_up_swiglu
        signature = dict(a="*bf16", wg="*i8", wu="*i8", out="*bf16")
        constants["UP_SCALE"] = up_scale
    signature.update(dict.fromkeys(constants, "constexpr"))
    source = ASTSource(kernel, signature, constexprs=constants)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options),
                            backend.get_module_map(), context)
    manager = ir.pass_manager(context)
    passes.common.add_canonicalizer(manager)
    passes.common.add_cse(manager)
    manager.run(module, "ftlpu_projection_canonicalize")
    path.write_text(module.str_nodebug() + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for dimension in ("m", "n", "k"):
        parser.add_argument(f"--{dimension}", type=int, required=True)
    parser.add_argument("--block-n", type=int, choices=(64, 128, 256), required=True)
    parser.add_argument("--block-m", type=int, choices=(32, 64, 128))
    parser.add_argument("--block-k", type=int, choices=(32, 64, 128), default=32)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--up-scale", type=float, help="select Gate/Up + SwiGLU and set the Up scale")
    args = parser.parse_args()
    try:
        export_ttir(args.output, args.m, args.n, args.k, args.block_n, args.block_k,
                    args.scale, args.up_scale, block_m=args.block_m)
    except ValueError as error:
        parser.error(str(error))
