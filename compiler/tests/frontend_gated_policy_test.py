"""Reject invalid direct-SiLU projection semantics and stale Plan choices."""

import argparse
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def replace_once(text, pattern, replacement):
    changed, count = re.subn(pattern, replacement, text)
    if count != 1 or changed == text:
        raise ValueError(f"expected exactly one change for {pattern!r}, got {count}")
    return changed


def remove_unit(text, attribute):
    return replace_once(text, r",\s*" + re.escape(attribute) + r"(?=\s*[,}])", "")


def invalid_kernels(kernel):
    packed = "direct sigmoid needs a packed independent W8 [up, gate] projection, BF16 gate and FP32 product"
    yield "joint-scales", remove_unit(kernel, "ftlpu.rhs_independent_halves"), packed
    yield "missing-fp32-product", remove_unit(kernel, "ftlpu.vector_require_fp32"), packed

    yield ("wrong-fp32-attribute",
           replace_once(kernel, r"ftlpu\.vector_require_fp32(?=\s*[,}])", "ftlpu.vector_require_fp32=false"), packed)

    # A second SSA input on the unary gate would introduce an extra reader
    # in the shared region, bypassing its two-operand lowering contract.
    values = re.findall(r'(%\w+)\s*=\s*"ftlpu\.kernel\.reshape"[^\n]+->\s*tensor<\d+x\d+xbf16>', kernel)
    if len(values) != 3:
        raise ValueError("expected a flattened pair and two BF16 half views")
    up, gate = values[-2:]
    unary = r'("ftlpu\.kernel\.vector_alu"\(\s*' + re.escape(gate) + r',\s*)' + re.escape(gate) + r'(?=\))'
    yield "extra-gate-reader", replace_once(kernel, unary, lambda m: m[1] + up), packed

    # Swap two in-range indices. Both types and the number of scales stay valid.
    offsets = re.compile(r'("ftlpu\.kernel\.slice_rows"\([^)]+\)\s*\{\s*offset\s*=\s*)([01])(?=\s*:\s*i64)')
    if sorted(index for _, index in offsets.findall(kernel)) != ["0", "1"]:
        raise ValueError("expected one pair of packed projection slices")
    swapped = offsets.sub(lambda m: m[1] + str(1 - int(m[2])), kernel)
    yield "swapped-halves", swapped, packed

    yield ("unknown-algorithm",
           replace_once(kernel, r'ftlpu\.silu_algorithm\s*=\s*"direct_sigmoid"', 'ftlpu.silu_algorithm="unknown"'),
           "invalid or unsupported SiLU algorithm")
    yield ("legacy-switch",
           replace_once(kernel, r"attributes\s*\{\s*ftlpu\.logical_inputs",
                        "attributes {ftlpu.experimental_vxm_columns, ftlpu.logical_inputs"),
           "direct sigmoid semantics conflict with explicit VXM switches")
    yield ("disabled-overlap",
           replace_once(kernel, r"^module\s*\{", "module attributes {ftlpu.projection_consumer_overlap = false} {"),
           "direct sigmoid requires projection consumer overlap")


def check_rejected(command, name, source, diagnostic, *, kernel_input=None):
    with TemporaryDirectory(prefix="gated-" + name + "-") as temp:
        folder = Path(temp).resolve()
        path, output = folder / "input.mlir", folder / "output.mlir"
        path.write_text(source, encoding="utf8")
        args = [*command, "--input", str(path), "--output", str(output)]
        if kernel_input is None:
            args.extend(["--pipeline", "ftlpu-kernel-to-plan"])
        else:
            args.extend(["--pipeline", "ftlpu-plan-to-tensor", "--kernel-input", str(kernel_input)])
        env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
        result = subprocess.run(args, cwd=folder, env=env, capture_output=True, encoding="utf8", errors="replace")
        if result.returncode != 1 or diagnostic not in result.stderr or output.exists():
            raise AssertionError(f"{name}: expected {diagnostic!r} with no output, got exit {result.returncode}, "
                                 f"output={output.exists()}\n{result.stderr[:1200]}")
        print(f"PASS {name}  {diagnostic}")


def check_additional_shapes(build, target):
    """Compile non-checkpoint aligned and partial halves through the public importer."""
    import torch
    from frontend_stage_replay_test import compile_tasks
    from ftlpu_frontend import export_model
    from ftlpu_frontend.block_linear import BlockLinear, direct_silu

    class Gated(torch.nn.Module):
        def __init__(self, k, h):
            super().__init__()
            self.first = BlockLinear.from_weight(torch.randn(2*h, k).bfloat16(), 320, independent_halves=True)
            self.last = BlockLinear.from_weight(torch.randn(k, h).bfloat16(), 320)

        def forward(self, x):
            up, gate = self.first(x).chunk(2, dim=-1)
            return self.last(direct_silu(gate) * up)

    suffix = ".exe" if os.name == "nt" else ""
    opt, compiler = (build / "compiler" / (name + suffix) for name in ("ftlpu_opt", "ftlpu-compile"))
    settings = dict(target_config=target, mxm_execution="ws", sxm_architecture="fifo", icu_compression="raw-macro")
    torch.set_num_threads(1)
    torch.manual_seed(20261224)
    for k, h in ((3520, 2560), (3520, 2816)):
        with TemporaryDirectory(prefix="gated-shape-") as tmp:
            folder = Path(tmp).resolve()
            bundle = folder / "bundle"
            x = torch.randn(320, k).bfloat16()
            export_model(Gated(k, h).eval(), bundle, example_inputs=(x,), backend_tool=opt,
                         backend_options=settings, backend_pipeline="ftlpu-kernel-to-plan",
                         verify_numerics=True, rtol=0, atol=0)
            plan = (bundle / "backend.mlir").read_text(encoding="utf8")
            if "ftlpu.plan.vxm_gate_return" not in plan:
                raise ValueError("missing direct gate in connected Plan")
            evidence = compile_tasks(compiler, settings, bundle / "bound.kernel.mlir", folder / "device")
            print(f"PASS K={k} H={h}  {evidence['tasks']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("case", "build-dir", "target-config"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--check-shapes", action="store_true", help="also compile two synthetic MAX shapes")
    args = parser.parse_args()
    bundle = args.case.resolve() / "bundle"
    opt = args.build_dir.resolve() / "compiler" / ("ftlpu_opt.exe" if os.name == "nt" else "ftlpu_opt")
    command = [str(opt), "--target-config", str(args.target_config.resolve()), "--icu-compression", "raw-macro",
               "--sxm-architecture", "fifo", "--mxm-execution", "ws"]
    bound = bundle / "bound.kernel.mlir"
    kernel = bound.read_text(encoding="utf8")
    unbound = (bundle / "model.kernel.mlir").read_text(encoding="utf8")
    plan = (bundle / "backend.mlir").read_text(encoding="utf8")
    bad_plan = remove_unit(plan, "ftlpu.plan.vxm_gate_return")
    for name, source, diagnostic in invalid_kernels(kernel):
        check_rejected(command, name, source, diagnostic)
    check_rejected(command, "unbound", unbound,
                   "explicit gated projection semantics require a connected Plan with logical input bindings")
    check_rejected(command, "missing-gate-return", bad_plan,
                   "incompatible Gate return routing", kernel_input=bound)
    if args.check_shapes:
        check_additional_shapes(args.build_dir.resolve(), args.target_config.resolve())


if __name__ == "__main__":
    main()
