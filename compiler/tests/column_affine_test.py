"""Positive and negative tests for explicitly rounded matrix affine columns.

Use a non-model width with an incomplete final word. The device output must
distinguish BF16 intermediate products from the unrounded alternative.
Requires MAX FIFO, raw-macro and the NVX2 FP32-I/O experimental targets.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ftlpu_frontend import export_model
from frontend_stage_replay_test import compile_tasks, digest


class Affine(torch.nn.Module):
    def forward(self, x, scale, shift):
        if x.dtype == torch.float32:
            x = x.bfloat16()
            mul = (scale.float() * x.float()).bfloat16()
            return (shift.float() + mul.float()).bfloat16()
        mul = (x.float() * scale.float()).bfloat16()
        return (mul.float() + shift.float()).bfloat16()


def check(args, dtype):
    suffix = ".exe" if os.name == "nt" else ""
    compiler = args.build / "compiler" / ("ftlpu-compile" + suffix)
    opt = compiler.with_name("ftlpu_opt" + suffix)
    folder = args.out / ("f32" if dtype == torch.float32 else "bf16")
    bundle, device = folder / "import", folder / "device"
    folder.mkdir(parents=True)
    settings = dict(
        target_config=args.target, icu_compression="raw-macro", sxm_architecture="fifo", mxm_execution="ws"
    )
    torch.manual_seed(32)
    example = tuple(torch.randn(320, 576).to(kind) for kind in (dtype, torch.bfloat16, torch.bfloat16))
    model = Affine()
    y = model(*example)
    x, scale, shift = example
    unrounded = (x.bfloat16().float() * scale.float() + shift.float()).bfloat16()
    changes = (y != unrounded).sum().item()
    assert changes > 0 and not torch.equal(y[:, -256:], unrounded[:, -256:])
    if dtype == torch.float32:
        raw = ((scale.float() * x).bfloat16().float() + shift.float()).bfloat16()
        assert not torch.equal(raw, y)
    export_model(
        model,
        bundle,
        example_inputs=example,
        backend_pipeline="ftlpu-kernel-to-plan",
        backend_tool=opt,
        backend_options=settings,
        verify_numerics=True,
        atol=0,
        rtol=0,
    )
    kernel = bundle / "bound.kernel.mlir"
    native = compile_tasks(compiler, settings, kernel, device)
    (task,) = native["tasks"]
    assert task["vxm_commands"] == 2 and task["weight_page_uses"] == 0
    plan = (device / "plan.mlir").read_text(encoding="utf8")
    attr = "ftlpu.plan.vxm_affine"
    assert plan.count(attr) == 1
    schedule = (device / "decoder_layer.schedule.mlir").read_text(encoding="utf8")
    assert schedule.count("ftlpu.schedule.native_vxm_frames") == 2
    expected = y.contiguous().view(torch.uint8).numpy().tobytes()
    (folder / "golden.bin").write_bytes(expected)
    src = kernel.read_text(encoding="utf8")
    cases = [
        ("false_marker", src, plan.replace(attr, attr + " = false")),
        ("invalid_type", src, plan.replace(attr, attr + " = 1 : i64")),
        ("missing_round", src.replace(",ftlpu.vector_require_fp32", "", 1), plan),
        ("wrong_op", src.replace('kind="multiply"', 'kind="add"'), plan),
        ("wrong_add", src.replace('kind="add"', 'kind="multiply"'), plan),
        (
            "reused_multiply",
            src.replace("(%v0, %arg2)", "(%v0, %v0)").replace("(%arg2, %v1)", "(%v1, %v1)"),
            plan,
        ),
    ]
    rejected = {}
    for name, text, candidate in cases:
        assert (src, plan) != (text, candidate)
        bad = folder / name
        bad.mkdir()
        (bad / "input.mlir").write_text(text, encoding="utf8")
        (bad / "plan.mlir").write_text(candidate, encoding="utf8")
        run = subprocess.run(
            [
                compiler,
                "--input-stage",
                "kernel",
                "--input",
                "input.mlir",
                "--icu-compression",
                "raw-macro",
                "--sxm-architecture",
                "fifo",
                "--mxm-execution",
                "ws",
                "--target-config",
                args.target,
                "--input-plan",
                "plan.mlir",
                "--require-resolved-handoffs",
                "--emit-device-tasks",
                "--verify-icu-issues",
                "--output",
                "tasks.json",
            ],
            cwd=bad,
            capture_output=True,
        )
        message = run.stderr + run.stdout
        (bad / "log.txt").write_bytes(message)
        assert run.returncode == 1 and not any(
            (bad / f).exists() for f in ("tasks.json", "task0.ftlpu", "model.ftlpum")
        ), name
        assert b"incompatible VXM affine region" in message or b"kernel fingerprint" in message.lower(), (
            name,
            message[-500:],
        )
        rejected[name] = message.decode(errors="replace").splitlines()[0][:180]
    report = dict(
        sha256=native["images"][0],
        width=576,
        frames=2,
        differ_from_fma=changes,
        rejected=rejected,
        expected=digest(folder / "golden.bin"),
        device_checked=False,
    )
    print(folder.name, report, flush=True)
    if args.run:
        runner = args.build / "runtime" / ("resident_stage_pair_runner" + suffix)
        with (folder / "run.log").open("wb") as out:
            subprocess.run(
                [runner, "--package", device / "model.ftlpum", device / "inputs.txt", folder / "actual"],
                check=True,
                env=dict(os.environ, FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo"),
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        assert (folder / "actual/output0.bin").read_bytes() == expected
        report["device_checked"] = True
    (folder / "review.json").write_text(json.dumps(report, indent=2) + "\n")
    print(folder.name, "passed", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "target", "out"):
        cli.add_argument("--" + key, type=lambda value: Path(value).resolve(), required=True)
    cli.add_argument("--run", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    for dtype in (torch.bfloat16, torch.float32):
        check(args, dtype)
