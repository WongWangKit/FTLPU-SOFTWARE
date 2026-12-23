"""Public Kernel -> physical Stream -> NVX1, including replay and rejection."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from nvx1_operator_coverage_test import cases, source


def check(compiler, target, root):
    opt = compiler.with_name("ftlpu_opt" + compiler.suffix)
    common = ["--target-config", target, "--icu-compression", "raw-macro"]
    def run(*args, reject=False):
        result = subprocess.run([*args, *common], cwd=root, capture_output=True, text=True)
        if (result.returncode == 0) == reject or result.returncode < 0:
            raise AssertionError((args, result.returncode, result.stderr[-2000:]))

    def stage(name, src, dst, reject=False):
        run(opt, "--input", src, "--output", dst, "--pipeline", "ftlpu-" + name, reject=reject)

    fixtures = [c for c in cases(32) if c[0] in ("add32", "gate", "l2", "softmax")]
    fixtures += [
        ("swish", "swish", [(3, 32, "bf16")], "3x32xbf16", ""),
        ("rms", "rms_norm", [(3, 32, "bf16"), (1, 32, "f32")], "3x32xbf16",
         "axis=-1:i64,epsilon=1.0e-5:f32"),
    ]
    for name, *params in fixtures:
        kernel = source(*params, root).replace("tensor<1x32xf32>", "tensor<32xf32>")
        (root / "kernel.mlir").write_text(kernel)
        stage("kernel-to-stream", "kernel.mlir", "stream.mlir")
        flow = (root / "stream.mlir").read_text()
        assert "ftlpu.stream." in flow and "ftlpu.schedule." not in flow
        assert "ftlpu.command." not in flow and "ftlpu.connected_graph_schedule" not in flow
        stage("verify-stream", "stream.mlir", "verified.mlir")
        for src in ("kernel", "stream"):
            run(compiler, "--input", src+".mlir", "--input-stage", src, "--output",
                src+".ftlpu", "--verify-icu-issues")
        image = (root/"kernel.ftlpu").read_bytes()
        assert b"NVX1" in image and image == (root/"stream.ftlpu").read_bytes(), name
        if name == "add32":
            assert "target_port = 0" in flow
            (root/"bad.mlir").write_text(flow.replace("target_port = 0", "target_port = 99", 1))
            stage("verify-stream", "bad.mlir", "bad.out", reject=True)
            stage("stream-to-schedule", "bad.mlir", "bad.out", reject=True)
            stage("kernel-to-tensor", "kernel.mlir", "tensor.mlir")
            stage("tensor-to-stream", "tensor.mlir", "second.mlir")
            stage("stream-to-schedule", "second.mlir", "schedule.mlir")
            assert "ftlpu.schedule.native_vxm_frames" in (root/"schedule.mlir").read_text()
            stage("verify-stream", "schedule.mlir", "bad.out", reject=True)
        print(name, "passed", flush=True)
    for name in ("sigmoid_multiply", "elementwise", "swish", "softmax", "l2_norm", "rms_norm"):
        (root/"old.mlir").write_text(
            f'module {{ func.func @old() {{ "ftlpu.stream.{name}_task"() : () -> ()\nreturn }} }}')
        stage("stream-to-schedule", "old.mlir", "bad.out", reject=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compile', type=Path, required=True)
    p.add_argument('--target-config', type=Path, required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(args.compile.resolve(), args.target_config.resolve(), Path(tmp))
