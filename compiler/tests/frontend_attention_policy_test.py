"""Verify saved column choices against the original semantic Kernel."""
import argparse
import os
from pathlib import Path

from frontend_plan_checks import check_rejected, remove_unit, replace_once


def invalid_plans(plan):
    required = {
        "column_flash": "NVX2 FlashAttention plan mismatch",
        "column_qk": "NVX2 FlashAttention plan mismatch",
        "vxm_qkv_overlap": "incompatible saved QKV overlap policy",
        "vxm_qk_products": "incompatible saved Q/K product policy",
        "vxm_split_results": "incompatible saved MXM result policy",
    }
    for name, diagnostic in required.items():
        key = "ftlpu.plan." + name
        yield "missing-" + name, remove_unit(plan, key), diagnostic
    yield ("boolean-column-qk", replace_once(plan, r"ftlpu\.plan\.column_qk(?=,)",
                                            "ftlpu.plan.column_qk = true"),
           "projected attention Plan requires a compatible graph, target and weight reservation")
    yield ("conflicting-groups",
           replace_once(plan, r"ftlpu\.plan\.grouped_output_pipeline(?=,)",
                        "ftlpu.plan.grouped_head_pipeline, ftlpu.plan.grouped_output_pipeline"),
           "invalid grouped output pipeline")


def check_shapes(opt, target, bandwidth=False):
    """Test the MAX paired-page threshold using the same importer as real weights."""
    import sys
    import tempfile
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from ftlpu_frontend import export_model
    from ftlpu_frontend.block_linear import BlockLinear
    from frontend_projected_attention import ProjectedAttention
    from frontend_stage_replay_test import compile_tasks

    torch.set_num_threads(1)
    compiler = opt.with_name("ftlpu-compile" + opt.suffix)
    settings = dict(target_config=target.resolve(), icu_compression="raw-macro",
                    sxm_architecture="fifo", mxm_execution="ws")
    if bandwidth:
        settings["projection_paging"] = "bandwidth"
    rng = torch.Generator().manual_seed(20261225)

    def projection(n, k):
        return BlockLinear.from_weight(torch.randn(n, k, generator=rng, dtype=torch.bfloat16), 320)

    for heads, hidden, expect_split in ((10, 1280, False), (16, 1920, False), (20, 2560, True)):
        projections = [projection(heads * 128, hidden) for _ in range(3)] + [projection(hidden, heads * 128)]
        model = ProjectedAttention(projections, [torch.ones(128), torch.full((128,), 2.)],
                                   heads=heads, width=128, epsilon=1.e-6, frequencies=16, theta=10000.).eval()
        inputs = torch.randn(320, 3, generator=rng), torch.randn(320, hidden, generator=rng, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            bundle, device = Path(tmp) / "bundle", Path(tmp) / "device"
            export_model(model, bundle, example_inputs=inputs, attention_precision="bf16_qkp",
                         backend_pipeline="ftlpu-kernel-to-plan", backend_tool=opt, backend_options=settings)
            plan = (bundle / "backend.mlir").read_text(encoding="utf8")
            for attr in ("column_qk", "column_flash", "vxm_split_results", "vxm_qkv_overlap"):
                if ("ftlpu.plan." + attr in plan) != expect_split:
                    raise AssertionError(f"incorrect {attr} for {heads} heads, K={hidden}")
            if bandwidth:
                # Narrow projections cannot lend out a second result bus.
                # The backend must keep the ordinary Plan for those shapes.
                selected = 'ftlpu.plan.projection_paging = "bandwidth"' in plan
                if selected != expect_split or (not selected and "ftlpu.plan.projection_paging" in plan):
                    raise AssertionError(f"incorrect bandwidth eligibility for {heads} heads, K={hidden}")
            # A correct-looking policy on its own did not catch a previous
            # broken split-port contract. Replay both sides of the boundary.
            compile_tasks(compiler, settings, bundle / "bound.kernel.mlir", device)
            print(f"PASS {heads} heads K={hidden} split={expect_split}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--check-shapes", action="store_true", help="also exercise synthetic MAX projection widths")
    parser.add_argument("--check-bandwidth", action="store_true",
                        help="check MAX PAGE_HOLD selection and fallback through the PyTorch frontend")
    args = parser.parse_args()
    folder = args.case.resolve() / "bundle"
    kernel = folder / "bound.kernel.mlir"
    source = kernel.read_text(encoding="utf8")
    if "experimental_vxm_" in source:
        raise ValueError("this test requires automatic column selection")
    plan = (folder / "backend.mlir").read_text(encoding="utf8")
    opt = args.build_dir.resolve() / "compiler" / ("ftlpu_opt.exe" if os.name == "nt" else "ftlpu_opt")
    command = [str(opt), "--target-config", str(args.target_config.resolve()), "--icu-compression", "raw-macro",
               "--sxm-architecture", "fifo", "--mxm-execution", "ws"]
    for name, mutation, diagnostic in invalid_plans(plan):
        check_rejected(command, name, mutation, diagnostic, kernel_input=kernel)
    if args.check_shapes:
        check_shapes(opt, args.target_config)
    if args.check_bandwidth:
        check_shapes(opt, args.target_config, bandwidth=True)


if __name__ == "__main__":
    main()
