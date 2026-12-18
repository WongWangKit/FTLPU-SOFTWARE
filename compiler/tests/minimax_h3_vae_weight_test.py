"""Probe H3 decoder pointwise W8 projections on synthetic BF16 activations, LPU-MAX FIFO."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from minimax_h3_attention_input_test import file_hash, measure_model_compute
from minimax_h3_visual_block_case import REVISION, VAE_CONFIG_SHA256, VAE_SHA256, VAE_SHARD
from wan_pre_ffn_test import SafeTensorFile, bf16_bits, compare, quantize
from wan_qkv_runtime_test import recorded_metrics
from wan_weight_quantization import dequantized_nk, scale_attributes
from import_hf_decoder_layer import bf16
from native_mxm_reference import ordered_native_gemm


# MiniMaxAI/MiniMax-H3. Pin the original F32 checkpoints, not a repacked subset.
CASES = {
    "audio": ("audio_vae", "dec_in_proj", "diffusion_pytorch_model.safetensors",
              "9a3c645ff892b376c6f5f4c8685964cd75474731af594ff058492a0000caabb6",
              "52c59e67ba8de5477c81bfbced0327aabf500f1bfdeefd5ee754529241cb26cb"),
    "video": ("vae", "decoder.proj_out", VAE_SHARD, VAE_CONFIG_SHA256, VAE_SHA256),
}
for tag in "qkv":
    CASES["visual-" + tag] = ("vae", "decoder.transformer_blocks.0.attn.to_" + tag,
                               *CASES["video"][2:])


def load_checkpoint(args, report):
    directory, name, filename, config_hash, shard_hash = CASES[args.case]
    path = args.model_dir / directory
    cfg = path / "config.json"
    if file_hash(cfg) != config_hash or file_hash(path / filename) != shard_hash:
        raise ValueError("expected the pinned official H3 checkpoint and configuration")
    config = json.loads(cfg.read_bytes())
    if args.case == "audio":
        # Pointwise Conv1d. Two independent channel sequences, 40 steps per channel.
        rows = 2 * (config["sampling_rate"] // int(np.prod(config["decoder_rates"])))
        shape = (config["latent_dim"], config["latent_channels"], 1)
    else:
        width = config["decoder_num_attention_heads"] * config["decoder_attention_head_dim"]
        if args.case == "video":
            # Independent normalized rows before unpacking patches.
            rows = 16
            channels = config["out_channels"] * int(np.prod(config["temporal_downsample_factors"]))
            shape = (channels * int(np.prod(config["spatial_downsample_factors"]))**2, width)
        else:
            # One block-0 projection, all heads. No RMSNorm, RoPE or attention.
            rows, shape = 320, (width, width)
            report.update(layer=0, heads=config["decoder_num_attention_heads"],
                          head_dim=config["decoder_attention_head_dim"])
        index = json.loads((path / "diffusion_pytorch_model.safetensors.index.json").read_bytes())
        if any(index["weight_map"][name + key] != filename for key in (".weight", ".bias")):
            raise ValueError("unexpected shard mapping")
    store = SafeTensorFile(path / filename)
    for suffix, expected in ((".weight", shape), (".bias", (shape[0],))):
        meta = store.header[name + suffix]
        if meta["dtype"] != "F32" or tuple(meta["shape"]) != expected:
            raise ValueError("unexpected H3 tensor contract")
    report.update(weight=name, config_sha256=config_hash, shard_sha256=shard_hash,
                  checkpoint_shape=shape, shard=filename)
    return rows, store.read(name + ".weight").reshape(shape[:2]), store.read(name + ".bias")


def kernel(out, x, codes, scales, bias):
    m, k = x.shape
    n = codes.shape[1]
    inputs = []
    signature = []

    def add(name, data, dtype):
        path = out / (name + "." + dtype)
        data.tofile(path)
        inputs.append(path.as_posix())
        ty = "tensor<" + "x".join(map(str, [*data.shape, dtype])) + ">"
        signature.append(f"%{name}: {ty}")
        return ty

    xt = add("x", bf16_bits(x), "bf16")
    wt = add("w", codes, "i8")
    acc = f"tensor<{m}x{n}xf32>"
    result, ty, op = "%p", acc, ""
    if bias is not None:
        bt = add("b", bf16_bits(bias), "bf16")
        result, ty = "%y", f"tensor<{m}x{n}xbf16>"
        op = (f'%y = "ftlpu.kernel.bias_add"(%p, %b) {{ftlpu.logical_name="bias"}} '
              f': ({acc}, {bt}) -> {ty}')
    attrs = f'm={m}:i64,k={k}:i64,n={n}:i64,unit="MXM",{scale_attributes(scales)}'
    return f"""module attributes {{ftlpu.native_output_pieces=true,ftlpu.vxm_output_each=true,ftlpu.vxm_rne_boundaries=true}} {{
  func.func @main({", ".join(signature)}) -> {ty} attributes {{
    ftlpu.logical_inputs={json.dumps(inputs)},ftlpu.artifact_directory="{out.as_posix()}"}} {{
    %p = "ftlpu.kernel.matmul"(%x, %w) {{{attrs},ftlpu.logical_name="proj"}} : ({xt}, {wt}) -> {acc}
    {op}
    return {result} : {ty}
  }}
}}
"""


def run(args, report):
    out = args.output_dir.resolve()
    target = json.loads(args.target_config.read_bytes())
    lanes = target["topology"]["lanes_per_tile"]
    tile = target["topology"]["tiles_per_slice"] * lanes
    if tile != 320 or target["sxm"]["transpose_architecture"] != "fifo":
        raise ValueError("requires the 320-wide H3 MAX FIFO configuration")
    m, weights, bias = load_checkpoint(args, report)
    n, k = weights.shape
    x = bf16(np.random.default_rng(report["seed"]).standard_normal((m, k), dtype=np.float32))
    codes, scales = quantize(weights, tile)
    if not np.isfinite(weights).all() or not np.isfinite(bias).all():
        raise ValueError("non-finite checkpoint")
    src = kernel(out, x, codes, scales, bias if args.bias else None)
    (out / "kernel.mlir").write_text(src, encoding="utf8")
    report.update(shape=[m, k, n], logical_macs=m*k*n, target_sha256=file_hash(args.target_config),
                  boundary="BF16 after bias" if args.bias else "FP32 before bias")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env["FTLPU_FILE_RUNNER_MODEL_SESSION"] = "1"

    def invoke(stage, tool, *argv):
        exe = args.build_dir.resolve() / (tool + (".exe" if os.name == "nt" else ""))
        report["stage"] = stage
        report["tools"][tool] = file_hash(exe)
        log = out / ("compiled_stage_file_runner.log" if stage == "execution" else stage + ".log")
        with log.open("wb") as f:
            subprocess.run([exe, *argv], cwd=out, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)

    invoke("compile", "compiler/ftlpu-compile", "--input", "kernel.mlir", "--input-stage", "kernel",
           "--target-config", args.target_config.resolve(), "--verify-icu-issues",
           "--icu-compression", "raw-macro", "--output", "projection.ftlpu")
    if b"NMX2" not in (out / "projection.ftlpu").read_bytes():
        raise ValueError("missing native MXM image")
    invoke("execution", "runtime/compiled_stage_file_runner",
           "projection.ftlpu", "inputs.txt", "actual", "runtime.pipeline.csv")
    runtime = (out / "compiled_stage_file_runner.log").read_text().split()
    if "host_operations=0" not in runtime or "sxm_architecture=fifo" not in runtime:
        raise ValueError("missing FIFO or unexpected host execution")
    invoke("export", "runtime/ftlpu_icu_program_export", "actual.runtime.ftlpu", "runtime_icu_programs",
           "--pre-execution-dir", "actual.pre_execution", "--compute-imem-segments")
    if not (out / "runtime_icu_programs/native_mxm_runs.csv").is_file():
        raise ValueError("missing executed native MXM commands")
    report.update(host_operations=0, sxm_architecture="fifo", stage="metrics")
    report["runtime"] = recorded_metrics(args.target_config, out, report["weight"])
    perf = measure_model_compute(out, report["runtime"]["output_ready_cycle"],
                                 target["throughput"]["mxms_per_hemisphere"], tile*tile,
                                 {report["weight"]: m*k*n}, vxm_slots=target["vxm"]["alus"])
    perf["net_mac"] = m*k*n / (perf["mxm_count"] * tile*tile * perf["compute_window"]["cycles"])
    report["compute_utilization"] = perf
    (out / "fu_utilization.json").write_text(json.dumps(perf, indent=2), encoding="utf8")
    report["stage"] = "compare"
    expected = ordered_native_gemm(x, dequantized_nk(codes, scales, tile).numpy().T, tile, lanes)
    checkpoint = x @ weights.T
    output = out / "actual.0.bin"
    if args.bias:
        actual = (np.fromfile(output, "<u2").astype("<u4") << 16).view("<f4")
        expected = bf16(expected + bf16(bias))
        checkpoint += bias
    else:
        actual = np.fromfile(output, "<f4")
    expected.tofile(out / "expected.f32")
    for key, ref in (("hardware_order_w8", expected), ("checkpoint_fp32", checkpoint)):
        report[key] = compare(actual, ref.ravel(), report["rtol"], report["atol"])
    report["bit_differences"] = int(np.count_nonzero(actual.view("u4") != expected.ravel().view("u4")))
    check = report["hardware_order_w8"]
    if (not np.isfinite(actual).all() or not np.isfinite(expected).all()
            or check["outside_tolerance"] or check["relative_l2"] > report["limit_relative_l2"]):
        raise ValueError("failed H3 hardware-order W8 comparison")
    report.update(stage="verified", status="passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build-dir", "model-dir", "target-config", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--bias", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = dict(status="failed", stage="inputs", command=[sys.executable, *sys.argv], seed=1216,
                  scope="Single projection diagnostic with synthetic BF16 inputs. No codec or cache.",
                  revision=REVISION, model="MiniMaxAI/MiniMax-H3", case=args.case, tools={},
                  raw_macro=True, persistent_state=[], precision="W8 per 320x320, BF16 scales and inputs, FP32 sums",
                  rtol=0.008, atol=2e-5, limit_relative_l2=0.001)
    try:
        run(args, report)
    finally:
        (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
