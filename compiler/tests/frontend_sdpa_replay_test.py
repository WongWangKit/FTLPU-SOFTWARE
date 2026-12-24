"""From a PyTorch SDPA module to a verified Stream replay and FIFO CModel.

The H3 fixture contains CPU-generated head inputs, not a captured DiT block.
Only attention is executed. No projection weights or persistent state are used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "compiler/tools"), str(ROOT / "tools")]
from ftlpu_frontend import export_model
from ftlpu_frontend.pipeline import backend_arguments
from lpu32_trace_utilization import measure_model_compute
from native_attention_reference import native_context
from native_icu_export_check import check_native_exports
from wan_q_projection_runtime_test import runtime_metrics


class Attention(torch.nn.Module):
    def forward(self, q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(folder, rows):
    source = json.loads((folder / "source.json").read_bytes())
    batch, tokens, heads, width = source["shape"]
    if (batch, heads, width) != (1, 1, 128) or not 0 < rows <= tokens:
        raise ValueError("expected one head of width 128 with enough tokens")
    inputs = []
    for key in "qkv":
        data = bytearray((folder / (key + ".bf16")).read_bytes())
        if len(data) != 2 * tokens * width or hashlib.sha256(data).hexdigest() != source["tensors"][key]["sha"]:
            raise ValueError(f"invalid {key} input or source digest")
        seq = torch.frombuffer(data, dtype=torch.bfloat16).reshape(1, tokens, 1, width)
        inputs.append(seq[:, :rows].transpose(1, 2).contiguous().clone())
    return tuple(inputs), source


def run(build, target, folder, out, rows):
    torch.set_num_threads(1)
    inputs, source = fixture(folder, rows)
    out.mkdir(parents=True, exist_ok=False)
    bundle, direct, replay = (out / name for name in ("bundle", "direct", "replay"))
    direct.mkdir()
    replay.mkdir()
    suffix = ".exe" if os.name == "nt" else ""
    opt = build / "compiler" / ("ftlpu_opt" + suffix)
    compiler = build / "compiler" / ("ftlpu-compile" + suffix)
    runner = build / "runtime" / ("compiled_stage_file_runner" + suffix)
    exporter = build / "runtime" / ("ftlpu_icu_program_export" + suffix)
    settings = dict(target_config=target, icu_compression="raw-macro", sxm_architecture="fifo", mxm_execution="ws")
    export_model(Attention().eval(), bundle, example_inputs=inputs, backend_options=settings,
                 backend_tool=opt, backend_pipeline="ftlpu-kernel-to-plan",
                 verify_numerics=True, rtol=0, atol=0, attention_precision="bf16_qkp",
                 input_provenance={"tokens": rows, "source": source})
    bound = bundle / "bound.kernel.mlir"
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo")
    options = backend_arguments(compiler, settings)

    def invoke(path, log, *args):
        with (out / "commands.jsonl").open("a", encoding="utf8") as record:
            print(json.dumps(dict(cwd=str(path), argv=list(map(str, args)))), file=record)
        with (path / (log + ".log")).open("wb") as log_file:
            subprocess.run(args, cwd=path, env=env, check=True, stdout=log_file, stderr=subprocess.STDOUT)

    invoke(direct, "compile", compiler, "--input-stage", "kernel", "--input", bound,
           *options, "--verify-icu-issues", "--output", "test.ftlpu")
    invoke(out, "stream", opt, "--pipeline", "ftlpu-kernel-to-stream", "--input", bound,
           *options, "--output", out / "stream.mlir")
    invoke(replay, "compile", compiler, "--input-stage", "stream", "--input", out / "stream.mlir",
           *options, "--verify-icu-issues", "--output", "test.ftlpu")

    def images(path):
        return [digest(path / name) for name in (path / "inputs.txt").read_text().splitlines()]

    physical = images(direct)
    if not physical or physical != images(replay) or digest(direct / "test.ftlpu") != digest(replay / "test.ftlpu"):
        raise ValueError("Stream replay changed the device program or inputs")
    invoke(replay, runner.stem, runner, "test.ftlpu", "inputs.txt", "actual", "runtime.pipeline.csv")
    invoke(replay, exporter.stem, exporter, "actual.runtime.ftlpu", "runtime_icu_programs",
           "--pre-execution-dir", "actual.pre_execution", "--compute-imem-segments")
    timing = runtime_metrics(replay)
    if timing["host_operations"] or "sxm_architecture=fifo" not in (replay / (runner.stem + ".log")).read_text().split():
        raise ValueError("expected FIFO ModelSession with zero host operations")
    check_native_exports(replay / "actual.runtime.ftlpu", replay / "runtime_icu_programs", {"NMX2", "NVX1"})
    config = json.loads(target.read_text(encoding="utf-8-sig"))
    topo, rate = config["topology"], config["throughput"]
    lanes = topo["lanes_per_tile"]
    word = lanes * topo["tiles_per_slice"] * config["mem"]["bytes_per_lane"]
    qkv = [t[0].transpose(0, 1).float().numpy() for t in inputs]
    expected = torch.from_numpy(native_context(*qkv, word, lanes)).bfloat16()
    raw = expected.contiguous().view(torch.uint8).numpy().tobytes()
    (replay / "expected.bin").write_bytes(raw)
    actual = (replay / "actual.0.bin").read_bytes()
    if actual != raw:
        raise ValueError("device output differs from the independent native BF16 reference")
    capacity = rate.get("mxm_rows", word) * rate.get("mxm_columns", word)
    stats = measure_model_compute(replay, timing["output_ready_cycle"], rate["mxms_per_hemisphere"],
                                  capacity, {"qk": rows * rows * 128, "pv": rows * rows * 128},
                                  vxm_slots=config["vxm"]["alus"])
    for key in ("input_to_output_ready", "compute_window"):
        win = stats[key]
        win["useful_mac"] = stats["logical_macs"] / (win["cycles"] * stats["mxm_count"] * capacity)
    with torch.no_grad():
        framework = Attention()(*inputs).reshape_as(expected)
    summary = dict(scope="single-head noncausal SDPA, no projections", shape=list(inputs[0].shape),
                   precision="bf16_qkp", state=[], exact_native_bf16=expected.numel(),
                   different_from_torch=int((expected.view(torch.int16) != framework.view(torch.int16)).sum()),
                   tools={tool.name: digest(tool) for tool in (opt, compiler, runner, exporter)},
                   target=digest(target), program=digest(replay / "test.ftlpu"), inputs=physical,
                   linked=digest(replay / "actual.runtime.ftlpu"), runtime=timing, utilization=stats)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(rows, "Stream replay identical,", expected.numel(), "BF16 exact against native reference")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("build-dir", "target-config", "fixture", "out"):
        cli.add_argument("--" + option, type=Path, required=True)
    cli.add_argument("--rows", type=int, default=8)
    args = cli.parse_args()
    run(args.build_dir.resolve(), args.target_config.resolve(), args.fixture.resolve(),
        args.out.resolve(), args.rows)
