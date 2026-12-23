"""Verify native vector planning, Plan replay and rejection of retired IR."""
import argparse
from pathlib import Path
import subprocess
import tempfile


KERNEL = """module {
  func.func @forward(%arg0: tensor<32x64xbf16>, %arg1: tensor<32xbf16>, %arg2: tensor<32x64xbf16>) -> tensor<32x32xbf16> attributes {ftlpu.logical_inputs = ["@DIR@/weights/arg0.bin", "@DIR@/weights/arg1.bin", "@DIR@/runtime_arg2.bin"], ftlpu.artifact_directory = "@DIR@"} {
    %v0 = "ftlpu.kernel.transpose"(%arg0) {permutation=array<i64: 1, 0>} : (tensor<32x64xbf16>) -> tensor<64x32xbf16>
    %v1 = "ftlpu.kernel.matmul"(%arg2, %v0) {m=32:i64,k=64:i64,n=32:i64,unit="MXM",rhs_scale=1.0:f32,mxm_precision="bf16"} : (tensor<32x64xbf16>, tensor<64x32xbf16>) -> tensor<32x32xf32>
    %v2 = "ftlpu.kernel.bias_add"(%v1, %arg1) {} : (tensor<32x32xf32>, tensor<32xbf16>) -> tensor<32x32xbf16>
    return %v2 : tensor<32x32xbf16>
  }
}
"""


def check(args, root):
    def run(*argv, reject=None):
        result = subprocess.run(argv, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        if reject is None:
            if result.returncode:
                raise AssertionError(result.stdout)
        elif result.returncode == 0 or reject not in result.stdout:
            raise AssertionError((argv, reject, result.stdout[-1000:]))

    (root / "weights").mkdir()
    for name, count in (("weights/arg0", 32 * 64), ("weights/arg1", 32), ("runtime_arg2", 32 * 64)):
        (root / (name + ".bin")).write_bytes(bytes(count * 2))
    source = KERNEL.replace("@DIR@", root.as_posix())
    (root / "kernel.mlir").write_text(source, encoding="utf8")
    base = [args.compile.resolve(), "--input-stage", "kernel", "--input", "kernel.mlir",
            "--target-config", args.target_config.resolve(), "--icu-compression", "raw-macro"]
    run(*base, "--emit-plan", "--output", "saved.mlir")
    plan = (root / "saved.mlir").read_text(encoding="utf8")
    assert "ftlpu.plan.vxm_output_each" in plan and "ftlpu.plan.vxm_rne_boundaries" in plan
    run(*base, "--input-plan", "saved.mlir", "--output", "native.ftlpu")
    assert b"NVX1" in (root / "native.ftlpu").read_bytes()
    schedule = (root / "decoder_layer.schedule.mlir").read_text(encoding="utf8")
    assert "ftlpu.schedule.native_vxm_frames " in schedule and "ftlpu.schedule.vxm " not in schedule
    for policy, error in (("vxm_output_each", "VXM repeat output policy changed"),
                          ("vxm_rne_boundaries", "resident BF16 rounding changed")):
        stale = plan.replace("ftlpu.plan." + policy, "ftlpu.plan.removed_policy", 1)
        (root / "stale.mlir").write_text(stale, encoding="utf8")
        run(*base, "--input-plan", "stale.mlir", "--output", "invalid.ftlpu", reject=error)
        disabled = source.replace("module {", "module attributes {ftlpu." + policy + "=false} {", 1)
        (root / "kernel.mlir").write_text(disabled, encoding="utf8")
        run(*base, "--emit-plan", "--output", "invalid.mlir", reject="NVX1 requires")
        (root / "kernel.mlir").write_text(source, encoding="utf8")
    for name in ("command_vxm.mlir", "command_bf16.mlir"):
        run(args.opt.resolve(), "--input", Path(__file__).resolve().parent / "Inputs" / name,
            "--output", "invalid.mlir", "--pipeline", "ftlpu-kernel-to-schedule",
            reject="ftlpu.command.vxm")
    for stage in ("schedule", "command"):
        op = "ftlpu." + stage + ".vxm"
        (root / "old.mlir").write_text("module { func.func @old() { " + op + " {} return } }")
        run(args.opt.resolve(), "--input", "old.mlir", "--output", "invalid.mlir",
            "--pipeline", "ftlpu-kernel-to-schedule", reject=op)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("compile", "opt", "target-config"):
        parser.add_argument("--" + key, required=True, type=Path)
    with tempfile.TemporaryDirectory() as directory:
        check(parser.parse_args(), Path(directory).resolve())
