"""Official Wan2.2 block self-attention inputs on MAX (graph -> raw macro -> CModel)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler/tools"))
from import_hf_decoder_layer import SafeTensorFile, bf16_bits, quantize_linear
from wan_weight_quantization import quantize, dequantized_nk, scale_attributes
from wan_qkv_numeric_report import apply_acceptance, assess
from wan_q_projection_runtime_test import runtime_metrics


def prepare(weights, reference, out, endpoint, branch="self_qkv"):
    cfg = json.loads((weights / "config.json").read_text())
    meta = json.loads((reference / "reference.json").read_text())
    provenance = json.loads((weights / "provenance.json").read_text())
    path = weights / "model.safetensors"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["checkpoint_sha256"]:
            raise ValueError("checkpoint differs from CPU reference")
    if meta["layer"] != provenance["layer"] or meta["revision"] != provenance["revision"]:
        raise ValueError("checkpoint provenance differs from reference")
    store = SafeTensorFile(path)
    prefix = f'blocks.{meta["layer"]}.'
    batch, tokens, dim = meta["shape"]
    heads = cfg["num_heads"]
    head_dim = dim // heads
    grid = meta["grid"]
    if batch != 1 or tokens != np.prod(grid) or dim != cfg["dim"] or dim % heads:
        raise ValueError("invalid Wan attention boundary")
    def read(file, shape):
        return torch.from_numpy(np.fromfile(reference / file, "<f4").reshape(shape))
    attention = "self_attn" if branch.startswith("self_") else "cross_attn"
    x_fp = None
    if branch.endswith("_out") and endpoint != "bias":
        raise ValueError("output projections terminate at the bias and BF16 cast")
    if branch == "text_kv":
        text_batch, tokens, text_dim = meta["text_shape"]
        if (text_batch, text_dim) != (1, dim):
            raise ValueError("invalid projected text boundary")
        x = read("projected_text.f32", (tokens, dim))
        input_label = "projected text [L,D], rounded to BF16"
    elif branch == "cross_q" or branch.endswith("_out"):
        boundary = "cross_input" if branch == "cross_q" else attention + ".context"
        x = read(boundary + ".w8.f32", (tokens,dim))
        x_fp = read(boundary + ".fp32.f32", (tokens,dim))
        input_label = boundary + " supplied at the operator boundary, rounded to BF16"
    else:
        x = read("hidden.f32", (1, tokens, dim))
        e = read("projected_timestep.f32", (1, 6, dim)) + torch.from_numpy(store.read(prefix + "modulation"))
        x = (F.layer_norm(x, (dim,), eps=cfg["eps"]) * (1 + e[:, 1]) + e[:, 0]).reshape(tokens, dim)
        input_label = "post-modulation self-attention activation [S,D], rounded to BF16"
    constants, nodes, outputs, checks = [], [], [], []
    def constant(name, data, dtype):
        data.tofile(out / name)
        desc = dict(shape=list(data.shape), dtype=dtype)
        constants.append(dict(**desc, file=str(out / name)))
        return dict(**desc, constant=len(constants)-1)
    activation = constant("activations.bf16", bf16_bits(x.numpy()), "bf16")
    def node(name, op, args, dtype):
        shape = [tokens, dim]
        spec = lambda a: "tensor<" + "x".join(map(str, [*a["shape"], a["dtype"]])) + ">"
        result = dict(shape=shape, dtype=dtype)
        params = ", ".join(f"%a{i}: {spec(arg)}" for i, arg in enumerate(args))
        argspec = ", ".join(spec(arg) for arg in args)
        operands = ", ".join(f"%a{i}" for i in range(len(args)))
        opname, attributes = op
        kernel = (f'module {{ func.func @operator({params}) -> {spec(result)} {{ '
                  f'%r = "ftlpu.kernel.{opname}"({operands}) {{{attributes}}} : ({argspec}) -> {spec(result)} '
                  f'return %r : {spec(result)} }} }}')
        nodes.append(dict(name=name, kernel=kernel, inputs=args, outputs=[result]))
        return dict(**result, node=len(nodes)-1, output=0)
    projections = {"text_kv": ("k","v"), "cross_q": ("q",), "self_qkv": ("q","k","v"),
                   "self_out": ("o",), "cross_out": ("o",)}
    for proj in projections[branch]:
        label = attention + "." + proj
        weight = store.read(prefix + label + ".weight")
        quantized, scale = quantize(weight,meta.get("weight_scale_block",0))
        rhs = constant(proj + ".i8", quantized, "i8")
        matmul = node(label, ("matmul", f'm={tokens}:i64, n={dim}:i64, k={dim}:i64, unit="MXM", {scale_attributes(scale)}'),
                      [activation, rhs], "f32")
        value = matmul
        if endpoint != "accumulator":
            bias = store.read(prefix + label + ".bias")
            bias_arg = constant(proj + ".bias.bf16", bf16_bits(bias), "bf16")
            value = node(label + ".bias", ("bias_add", ""), [matmul, bias_arg], "bf16")
        if endpoint == "attention_inputs" and proj != "v":
            gamma = constant(proj + ".gamma.f32", store.read(prefix + attention + ".norm_" + proj + ".weight"), "f32")
            attrs = f'epsilon={cfg["eps"]:.9e}:f32'
            if attention == "cross_attn":
                value = node(label + ".norm", ("rms_norm", attrs + ", axis=-1:i64"), [value, gamma], "f32")
            else:
                attrs += (f', head_dim={head_dim}:i64, grid=array<i64: {", ".join(map(str, grid))}>, '
                          'theta=1.000000e+04:f32')
                value = node(label + ".norm_rope", ("grid_rotary_rms_norm", attrs), [value, gamma], "f32")
        if endpoint == "attention_inputs":
            def from_heads(precision):
                return read(f"{label}.{precision}.f32", (1, heads, tokens, head_dim)).transpose(1, 2).reshape(tokens, dim)
            acc, fp = from_heads("w8"), from_heads("fp32")
        else:
            scaled = dequantized_nk(quantized,scale,meta.get("weight_scale_block",0))
            acc = F.linear(x.bfloat16().float(), scaled.bfloat16().float())
            fp = F.linear(x if x_fp is None else x_fp, torch.from_numpy(weight))
            if endpoint == "bias":
                acc = (acc + torch.from_numpy(bias).bfloat16().float()).bfloat16().float()
                fp += torch.from_numpy(bias)
        outputs.append(value)
        acc.contiguous().numpy().tofile(out / (proj + ".expected.f32"))
        fp.contiguous().numpy().tofile(out / (proj + ".fp32.f32"))
        checks.append(dict(name=proj, dtype=value["dtype"], scale=np.asarray(scale).tolist()))
    graph = dict(format="ftlpu.logical-kernel-graph.v1", constants=constants, nodes=nodes, outputs=outputs)
    (out / "graph.json").write_text(json.dumps(graph, indent=2))
    return dict(endpoint=endpoint, attention=attention, precision="W8A16", shape=[1,tokens,heads,head_dim], grid=grid,
                model=meta.get("repository", "diagnostic"), layer=meta["layer"],
                input=input_label,weight_scale_block=meta.get("weight_scale_block",0),
                output_order="token, head, channel", persistent_state=[],
                revision=meta["revision"], checkpoint_sha256=meta["checkpoint_sha256"], outputs=checks,
                limit_relative_l2=0.001, rtol=0.008, atol=0.00002)


def execute_graph(build, target, out, title, *, progress=False, connected=False, compile_only=False, input_plan=None,
                  direct_compile=False):
    env = {k:v for k,v in os.environ.items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo")
    if progress:
        env.update(FTLPU_SESSION_PROGRESS="1",FTLPU_GRAPH_PROGRESS="1")
    def run(area, name, *argv, log_name=None):
        exe = build.resolve() / area / (name + (".exe" if os.name == "nt" else ""))
        with (out / ((log_name or name) + ".log")).open("wb") as log:
            subprocess.run([exe, *argv], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if (input_plan is not None or direct_compile) and not connected:
        raise ValueError("direct compilation or Plan replay requires the connected Kernel compiler")
    if connected:
        run("compiler", "ftlpu-graph-compile", "--input", "graph.json", "--output", out/"kernel.mlir",
            "--emit-kernel")
        if input_plan is not None or direct_compile:
            plan_args = ["--input-plan", Path(input_plan).resolve()] if input_plan is not None else []
            run("compiler", "ftlpu-compile", "--input", "kernel.mlir", "--output", out/"test.ftlpu",
                "--input-stage", "kernel", *plan_args, "--target-config", target.resolve(),
                "--icu-compression", "raw-macro", "--sxm-architecture", "fifo", "--verify-icu-issues",
                log_name="plan-to-executable")
        else:
            run("compiler", "ftlpu_opt", "--input", "kernel.mlir", "--output", "schedule.mlir",
                "--target-config", target.resolve(), "--pipeline", "ftlpu-kernel-to-schedule",
                "--icu-compression", "raw-macro", "--sxm-architecture", "fifo", log_name="kernel-to-schedule")
    else:
        run("compiler", "ftlpu-graph-compile", "--input", "graph.json", "--output", "schedule.mlir",
            "--target-config", target.resolve(), "--inputs-dir", out)
    if input_plan is None and not direct_compile:
        run("compiler", "ftlpu_opt", "--input", "schedule.mlir", "--output", "command.mlir",
            "--target-config", target.resolve(), "--pipeline", "ftlpu-schedule-to-commands",
            "--icu-compression", "raw-macro", "--sxm-architecture", "fifo")
        run("compiler", "ftlpu-translate", "--input", "command.mlir", "--output", "test.ftlpu",
            "--icu-compression", "raw-macro", "--verify-icu-issues")
    if compile_only:
        return
    run("runtime", "compiled_stage_file_runner", "test.ftlpu", "inputs.txt", "actual", "runtime.pipeline.csv")
    run("runtime", "ftlpu_icu_program_export", "actual.runtime.ftlpu", "runtime_icu_programs",
        "--pre-execution-dir", "actual.pre_execution", "--compute-imem-segments")
    return recorded_metrics(target,out,title)


def compare_recorded_inputs(fixture,recording):
    def describe(directory):
        graph=json.loads((directory/"graph.json").read_text())
        for c in graph["constants"]:
            path=Path(c["file"])
            with path.open("rb") as stream:
                c["sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
            c["file"]=path.name
        return graph
    if describe(fixture)!=describe(recording):
        raise ValueError("recorded graph or constants differ from freshly prepared official inputs")


def recorded_metrics(target,out,title):
    for path in ("actual.runtime.ftlpu","runtime_icu_programs/index.csv","runtime.pipeline.csv","actual.0.bin"):
        if not (out/path).is_file():
            raise ValueError("missing recorded device artifact: "+path)
    metrics = runtime_metrics(out)
    memory = json.loads(target.read_text(encoding="utf-8-sig")).get("external_memory", {})
    rate = memory.get("ddr_effective_peak_bytes_per_second")
    if rate is None and "ddr_peak_bandwidth_mbytes_per_second" in memory:
        rate = memory["ddr_peak_bandwidth_mbytes_per_second"] * 1_000_000
    if rate is not None and metrics.get("ddr_peak_bytes_per_second") != rate:
        raise ValueError("simulated DDR bandwidth differs from the requested target")
    if "lpu_clock_mhz" in memory and metrics.get("lpu_clock_hz") != memory["lpu_clock_mhz"] * 1_000_000:
        raise ValueError("simulated LPU clock differs from the requested target")
    if metrics["host_operations"]:
        raise ValueError("unexpected host compute")
    sys.path.insert(0, str(ROOT / "tools"))
    from run_dense_pipelines import embedded_viewer
    if not (out/"pipeline.html").exists() or (out/"pipeline.html").stat().st_mtime < (out/"runtime.pipeline.csv").stat().st_mtime:
        embedded_viewer(ROOT / "tools/pipeline_viewer", out / "runtime.pipeline.csv", out / "pipeline.html", title)
    return metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=ROOT.parent / "outputs/wan2_2_ti2v_5b/block0")
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--branch", choices=("self_qkv", "text_kv", "cross_q", "self_out", "cross_out"), default="self_qkv")
    cli.add_argument("--endpoint", choices=("accumulator","bias","attention_inputs"), default="attention_inputs")
    cli.add_argument("--w8-reference", choices=("pytorch_w8", "hardware_order_w8"), default="hardware_order_w8")
    cli.add_argument("--build", type=Path, default=ROOT / "build-max")
    cli.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    args = cli.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(status="preparing", endpoint=args.endpoint)
    def save():
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    try:
        summary.update(prepare(args.weights, args.reference, out, args.endpoint, args.branch), status="running",
                       acceptance_reference=args.w8_reference)
        save()
        summary["runtime"] = execute_graph(args.build, args.target, out,
                        f"Wan block {args.endpoint}, {summary['shape'][1]} tokens")
        report = assess(out, args.weights, args.target)
        (out / "numerical_report.json").write_text(json.dumps(report, indent=2))
        if not apply_acceptance(summary, report, args.w8_reference):
            raise ValueError(summary["error"])
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        main()
