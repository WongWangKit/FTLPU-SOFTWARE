"""Exercise public entry points with no Python ML dependencies."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def check_qwen_plan(args, root, name):
    tests = Path(__file__).resolve().parent
    source = tests.parent / "examples" / f"{name}_decoder_layer" / "decoder_layer_seq32.kernel.mlir"

    def lower(path, stage):
        output = root / f"{name}.{stage}.mlir"
        subprocess.run([args.opt, "--input", path, "--output", output, "--pipeline", "ftlpu-" + stage,
                        "--target-config", args.target], check=True)
        return output

    plan = lower(source, "kernel-to-plan").read_text()
    assert 'strategy = "attention"' in plan and 'strategy = "ffn"' in plan, name


def main():
    parser = argparse.ArgumentParser()
    for tool in ("opt", "compile", "graph", "target"):
        parser.add_argument("--"+tool, required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        source = root / "graph.json"
        kernel = root / "input.mlir"
        result = root / "out.mlir"
        spec = dict(shape=[2, 64], dtype="f32")
        data = root / "scores.f32"
        data.write_bytes(bytes(2*64*4))
        source.write_text(json.dumps({
            "format": "ftlpu.logical-kernel-graph.v1",
            "constants": [dict(**spec, file=str(data))],
            "nodes": [dict(name="softmax", inputs=[dict(**spec, constant=0)], outputs=[spec],
                           kernel='module {func.func @stage(%x: tensor<2x64xf32>) -> tensor<2x64xf32> { '
                                  '%y = "ftlpu.kernel.softmax"(%x) {axis=-1:i64, scale=1.0:f32, causal=false} '
                                  ': (tensor<2x64xf32>) -> tensor<2x64xf32> return %y : tensor<2x64xf32> }}')],
            "outputs": [dict(**spec, node=0, output=0)]}))
        subprocess.run([args.graph, "--input", source, "--output", kernel, "--emit-kernel"], check=True)
        assert "ftlpu.kernel.softmax" in kernel.read_text()
        # Verify the imported graph independently of the target's Softmax tile support.
        subprocess.run([args.opt, "--input", kernel, "--output", result,
                        "--pipeline", "ftlpu-kernel-to-kernel", "--target-config", args.target], check=True)
        assert "ftlpu.kernel.softmax" in result.read_text()
        for model in ("qwen2_5_1_5b", "qwen3_0_6b"):
            check_qwen_plan(args, root, model)
        for tool, flag, value in ((args.opt, "--pipeline", "ftlpu-unknown-to-kernel"),
                                  (args.compile, "--input-stage", "unknown")):
            proc = subprocess.run([tool, "--input", kernel, "--output", result, flag, value],
                                  stderr=subprocess.PIPE)
            assert proc.returncode and b"unknown" in proc.stderr, proc.stderr


if __name__ == "__main__":
    main()
