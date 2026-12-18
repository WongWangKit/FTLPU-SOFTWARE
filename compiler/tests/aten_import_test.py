"""Exercise real torch.export programs. Optional raw-macro replay."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ftlpu_frontend.aten import import_exported_program


class Matmul(torch.nn.Module):
    def forward(self, x, w):
        return x.float() @ w.T.float()


class Attention(torch.nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v)


class Softmax(torch.nn.Module):
    def forward(self, x):
        return torch.softmax(x, -1)


def check(root, build, target, qwen_weights=None, video=False, device_cases=None):
    torch.manual_seed(37)
    torch.set_num_threads(1)
    suffix = ".exe" if os.name == "nt" else ""
    graph_compiler = build / "compiler" / ("ftlpu-graph-compile" + suffix) if build else None

    def emit(label, module, bindings, **options):
        exported = torch.export.export(module, tuple(bindings.values()))
        folder = root / label
        import_exported_program(exported, bindings, folder, graph_compiler=graph_compiler, **options)
        graph = json.loads((folder / "graph.json").read_text())
        if graph_compiler:
            text = (folder / "kernel.mlir").read_text()
            assert "ftlpu.kernel." in text
        return graph

    def execute(label, expected):
        if not target or (device_cases and label not in device_cases):
            return
        folder = root / label

        env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
        env.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo")

        def run(area, name, *args):
            command = [build / area / (name + suffix), *args]
            with (folder / (name + ".log")).open("wb") as log:
                subprocess.run(command, cwd=folder, env=env, check=True,
                               stdout=log, stderr=subprocess.STDOUT)

        run("compiler", "ftlpu-compile", "--input-stage", "kernel", "--input", "kernel.mlir",
            "--target-config", target, "--output", "test.ftlpu", "--icu-compression", "raw-macro",
            "--verify-icu-issues", "--sxm-architecture", "fifo")
        run("runtime", "compiled_stage_file_runner", "test.ftlpu", "inputs.txt", "actual",
            "runtime.pipeline.csv")
        run("runtime", "ftlpu_icu_program_export", "actual.runtime.ftlpu",
            "runtime_icu_programs", "--pre-execution-dir", "actual.pre_execution",
            "--compute-imem-segments")
        assert "host_operations=0" in (folder / "compiled_stage_file_runner.log").read_text().split()
        if callable(expected):
            expected = expected(folder)
        actual = (folder / "actual.0.bin").read_bytes()
        reference = expected.detach().contiguous().view(torch.uint8).numpy().tobytes()
        (folder / "expected.bin").write_bytes(reference)
        assert actual == reference, label
        print(label, expected.numel(), expected.dtype, "exact")

    def reject(label, mod, bindings, error):
        try:
            emit(label, mod, bindings)
        except ValueError as exc:
            assert error in str(exc), str(exc)
            assert not (root / label / "graph.json").exists()
        else:
            raise AssertionError(f"accepted {label}")

    x, w = torch.randint(-3, 4, (2, 32, 64)).bfloat16().unbind()
    mm = Matmul()
    q, k = torch.randint(-3, 4, (2, 8, 128)).bfloat16().unbind()
    graph = emit("matmul", mm, dict(x=q, w=k))
    assert graph["outputs"][0]["dtype"] == "f32"
    assert "transpose" in graph["nodes"][0]["kernel"]
    execute("matmul", mm(q, k))
    linear = torch.nn.Linear(64, 32, dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.copy_(w)
        linear.bias.copy_(torch.arange(32) - 16)
    graph = emit("linear", linear, {"input": x})
    assert len(graph["constants"]) == 3 and "bias_add" in graph["nodes"][-1]["kernel"]
    execute("linear", linear(x))
    emit("softmax", Softmax(), dict(x=x.float()))
    q, k, v = torch.randn(3, 1, 2, 32, 64).bfloat16().unbind()
    graph = emit("sdpa", Attention(), dict(q=q, k=k, v=v), attention_precision="bf16_qkp")
    assert "bf16_qkp" in graph["nodes"][3]["kernel"]
    assert graph["outputs"][0]["shape"] == list(q.shape)
    reject("implicit_precision", Attention(), dict(q=q, k=k, v=v), "attention_precision")
    reject("unsupported", torch.nn.ReLU(), {"input": x}, "aten.relu")
    reject("bad_width", mm, dict(x=x[:, :31], w=w[:, :31]), "divisible by 32")
    reject("bad_dtype", mm, dict(x=x.half(), w=w.half()), "expected BF16")
    reject("bad_binding", mm, dict(x=x, z=w), "expected input names")
    if qwen_weights or video:
        config = json.loads(target.read_text(encoding="utf-8-sig"))
        topology = config["topology"]
        word = topology["tiles_per_slice"] * topology["lanes_per_tile"] * config["mem"]["bytes_per_lane"]
    if qwen_weights:
        from import_hf_decoder_layer import SafeTensorFile
        from minimax_h3_attention_input_test import native_lanes, projection_reference_order
        reader = SafeTensorFile(qwen_weights)
        # A reduction slice of layer 0, not a full normalized projection.
        x = reader.read("model.language_model.embed_tokens.weight")[:32, :128]
        w = reader.read("model.language_model.layers.0.linear_attn.in_proj_a.weight")[:, :128]
        emit("qwen35_slice", mm, dict(x=torch.from_numpy(x).bfloat16(), w=torch.from_numpy(w).bfloat16()))
        execute("qwen35_slice", lambda folder: torch.from_numpy(
            projection_reference_order(x, w.T, word, None, native_lanes(folder, config))))
    if video:
        import numpy as np
        from wide_bf16_attention_tail_test import attention_reference
        rng = np.random.default_rng(7124)
        inputs = [torch.from_numpy(rng.standard_normal((rows, 1, 64), dtype=np.float32)).bfloat16()
                  for rows in (9, word + 7, word + 7)]
        emit("fx_sdpa", Attention(), {name: a.transpose(0, 1)[None] for name, a in zip("qkv", inputs)},
             attention_precision="bf16_qkp")

        def reference(folder):
            result = attention_reference([a.float().numpy() for a in inputs], folder, config, word)
            return torch.from_numpy(result).transpose(0, 1)[None].bfloat16()

        execute("fx_sdpa", reference)
    print("ATen importer passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--target-config", type=Path, help="also run MatMul and Linear on CModel")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--qwen-weights", type=Path, help="also check a Qwen3.5 layer-0 projection slice")
    parser.add_argument("--video", action="store_true", help="also check ragged SDPA against the H3 reference")
    parser.add_argument("--device-case", action="append",
                        choices=("matmul", "linear", "qwen35_slice", "fx_sdpa"),
                        help="select device replays independently (repeatable, default: all enabled cases)")
    args = parser.parse_args()
    if args.device_case:
        if not args.target_config:
            parser.error("--device-case requires --target-config")
        if "qwen35_slice" in args.device_case and not args.qwen_weights:
            parser.error("qwen35_slice requires --qwen-weights")
        if "fx_sdpa" in args.device_case:
            args.video = True
    if args.target_config and not args.build_dir:
        parser.error("--target-config requires --build-dir")
    if (args.video or args.qwen_weights) and not args.target_config:
        parser.error("--video and --qwen-weights require --target-config")
    with tempfile.TemporaryDirectory() as tmp:
        check((args.out or Path(tmp)).resolve(), args.build_dir and args.build_dir.resolve(),
              args.target_config and args.target_config.resolve(), args.qwen_weights, args.video, args.device_case)
