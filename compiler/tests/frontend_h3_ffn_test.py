"""Official H3 DiT block 0 weights through PyTorch export, Kernel and Plan replay."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from safetensors import safe_open
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "compiler/tools"), str(ROOT / "tools")]
from ftlpu_frontend import export_model
from ftlpu_frontend.block_linear import BlockLinear, direct_silu
from ftlpu_frontend.bundle import validate_bundle
from lpu32_trace_utilization import measure_model_compute
from native_icu_export_check import check_native_exports
from block_weight_quantization import dequantized_nk
from frontend_stage_replay_test import artifacts, compile_tasks, digest


class FeedForward(nn.Module):
    """The modulated input to down-projection boundary, excluding the residual."""

    def __init__(self, up_gate, down):
        super().__init__()
        self.up_gate = up_gate
        self.down = down

    def forward(self, hidden):
        up, gate = self.up_gate(hidden).chunk(2, dim=-1)
        activated = direct_silu(gate) if self.up_gate.independent_halves else nn.functional.silu(gate)
        return self.down(activated * up)


def checkpoint(weights):
    cfg, path = weights / "config.json", weights / "model.safetensors"
    meta = json.loads((weights / "provenance.json").read_bytes())
    config = json.loads(cfg.read_bytes())
    if (meta["repo"] != "MiniMaxAI/MiniMax-H3" or meta["layer"] != 0
            or meta["revision"] != "12253298adb81e36757eabebb81d2ba1c0cc70cc"
            or config["_class_name"] != "MiniMaxH3Transformer3DModel"
            or (config["hidden_size"], config["ffn_dim"]) != (5376, 14336)
            or meta["config_sha256"] != "74c11bff524336576096993cbfcdcdc2ef4fa2fa4409df693bdcbc6c666282ae"
            or meta["subset_sha256"] != "f4fee6e55c9168e95d2d3c55f42b9b763af22b0f9dbed93b2cac172afb067b85"
            or digest(cfg) != meta["config_sha256"] or digest(path) != meta["subset_sha256"]):
        raise ValueError("expected the official H3 layer 0 FFN checkpoint subset")
    return config, meta, path


def load_ffn_module(path, width, inner, crop, block, independent_gate, *, open_file=safe_open):
    """Build the same two W8 projections from an authenticated full shard or subset."""
    with open_file(str(path), framework="pt") as store:
        prefix = "transformer_blocks.0.ff."
        first = store.get_tensor(prefix + "net.0.proj.weight")
        last = store.get_tensor(prefix + "net.2.weight")
        if (first.shape != (2 * inner, width) or last.shape != (width, inner)
                or first.dtype != torch.bfloat16 or last.dtype != torch.bfloat16):
            raise ValueError("unexpected H3 projection weights")
        if crop:
            width, h = 320, 576
            first = torch.cat((first[:h, :width], first[inner:inner+h, :width]))
            last = last[:width, :h]
        return FeedForward(BlockLinear.from_weight(first, block, independent_halves=independent_gate),
                           BlockLinear.from_weight(last, block)).eval(), width


def load_fixture(weights, source, crop, block, independent_gate=False, *, rows=320):
    config, meta, path = checkpoint(weights)
    width, inner = config["hidden_size"], config["ffn_dim"]
    module, width = load_ffn_module(path, width, inner, crop, block, independent_gate)
    x = torch.from_numpy(np.fromfile(source, "<u2")).view(torch.bfloat16)
    if rows <= 0 or x.numel() != rows * width or not torch.isfinite(x).all():
        raise ValueError(f"expected a finite BF16 S{rows} boundary with the selected width")
    origin = dict(repo=meta["repo"], revision=meta["revision"], layer=0, crop=crop,
                  input=str(source), input_sha256=digest(source), checkpoint_sha256=meta["subset_sha256"],
                  precision="block INT8, BF16 scale and dequantized weight, BF16 activations",
                  block=block, state=[])
    if independent_gate:
        origin.update(independent_gate=True, silu_algorithm="direct_sigmoid")
    return module, x.reshape(rows, width), origin


def reference(args, report):
    """Validate the requested scope and prepare its reference before launching a long task."""
    src = report["source"]
    if (args.crop != src["crop"] or digest(args.input) != src["input_sha256"]
            or args.independent_gate != src.get("independent_gate", False)):
        raise ValueError("requested FFN scope or input does not match the compiled invocation")
    if args.crop:
        from native_mxm_reference import ordered_native_gemm
        from minimax_h3_packed_swiglu import hardware_swiglu
        module, hidden, origin = load_fixture(args.weights, args.input.resolve(), True, 320)
        if origin["checkpoint_sha256"] != src["checkpoint_sha256"]:
            raise ValueError("reference checkpoint changed")

        def project(x, layer):
            weight = dequantized_nk(layer.codes.T.numpy(), layer.scales.numpy(), 320)
            dot = ordered_native_gemm(x.float().numpy(), weight.T.contiguous().numpy(), 320, 16)
            return torch.from_numpy(dot).bfloat16().float()

        up, gate = project(hidden, module.up_gate).chunk(2, dim=-1)
        return project(hardware_swiglu(up, gate, native=True), module.down).numpy()
    if args.reference is None:
        raise ValueError("provide the independently recorded full-width native_order_w8.f32")
    _, meta, _ = checkpoint(args.weights)
    audit = json.loads((args.reference.parent / "audit.json").read_bytes())
    if args.independent_gate:
        # The original independent-grid reference predates target hashes in its audit.
        target = "ab2cd9ebc585dac6af0095de097b3166f60c55eb89e6db6b2f75cc21ad9dcd73"
        if (audit.get("target", target) != target or
                [audit["input"], audit["independent"], audit["w2"]] != report["logical"]):
            raise ValueError("independent weight grid or input differs from reference")
    else:
        target = audit["target"]
    if (meta["subset_sha256"] != src["checkpoint_sha256"] or audit["input"] != src["input_sha256"]
            or audit["subset"] != src["checkpoint_sha256"] or target != report["target"]
            or audit["revision"] != src["revision"]
            or digest(args.reference) != audit["reference"]["native_order_w8"]["sha256"]):
        raise ValueError("unexpected reference, inputs or hardware")
    return np.fromfile(args.reference, "<f4").reshape(320, 5376)


def check_execution(args, out, target, config, suffix):
    """Verify an actual MAX single-task invocation, independently of its static schedule."""
    if not __debug__:
        raise ValueError("native image checks require assertions enabled")
    report = json.loads((out / "compile.json").read_bytes())
    src = report["source"]
    expected = reference(args, report)
    bundle = out / "bundle"
    validate_bundle(bundle)
    if (json.loads((bundle / "input_provenance.json").read_bytes()) != src
            or [digest(bundle / p) for p in ("runtime_arg0.bin", "weights/arg1.bin", "weights/arg2.bin")]
            != report["logical"] or report["logical"][0] != src["input_sha256"]):
        raise ValueError("logical input or provenance mismatch")
    folder = out / "device"
    actual = folder / "actual"
    if "plan" in report and (digest(bundle / "backend.mlir") != report["plan"]
                             or digest(folder / "plan.mlir") != report["plan"]
                             or digest(bundle / "bound.kernel.mlir") != report["bound_kernel"]):
        raise ValueError("bound Kernel or verified Plan changed after compilation")
    if args.execute and "plan" not in report:
        raise ValueError("recompile before execution to record the bound Kernel and Plan")
    if (digest(target) != report["target"] or config["sxm"]["transpose_architecture"] != "fifo"
            or any(report[k] != v for k, v in artifacts(folder).items()) or len(report["tasks"]) != 1):
        raise ValueError("expected the verified single-task MAX FIFO package and inputs")
    runtime = args.runtime_dir.resolve() if args.runtime_dir else args.build_dir.resolve() / "runtime"
    runner = runtime / ("resident_stage_pair_runner" + suffix)
    exporter = runtime / ("ftlpu_icu_program_export" + suffix)
    provenance = actual / "invocation.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_SESSION_PROGRESS="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo")
    if args.execute:
        actual.mkdir()
        command = [str(p) for p in (runner, "--package", folder / "model.ftlpum", folder / "inputs.txt", actual)]
        provenance.write_text(json.dumps(dict(command=command, runner=digest(runner),
                                              package=report["package"]), indent=2), encoding="utf8")
        with (actual / "execution.log").open("wb") as log:
            subprocess.run(command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    if provenance.exists():
        report["invocation_record"] = json.loads(provenance.read_bytes())
        if report["invocation_record"]["package"] != report["package"]:
            raise ValueError("wrong package in invocation record")
    else:
        report["invocation_record"] = None  # Older direct runner logs lack a launch-time digest.
    report["audit_tools"] = {p.name: digest(p) for p in (runner, exporter) if p.is_file()}
    log = (actual / "execution.log").read_text(encoding="utf-8-sig")
    completed = [line for line in log.splitlines() if line.startswith("completed task ")]
    if (len(completed) != 1 or not completed[0].startswith("completed task 0 ")
            or not {"host_operations=0", "device_copies=0"} <= set(completed[0].split())):
        raise ValueError("missing device completion or unexpected host operation")
    task = actual / "task0"
    image, icu = task / "actual.runtime.ftlpu", task / "runtime_icu_programs"
    if not icu.exists():
        with (task / "export.log").open("wb") as log_file:
            subprocess.run([exporter, image, icu, "--pre-execution-dir", task / "actual.pre_execution",
                            "--compute-imem-segments"], env=env, check=True, stdout=log_file,
                           stderr=subprocess.STDOUT)
    checked = check_native_exports(image, icu, {"NMX2", "NVX2" if args.independent_gate else "NVX1"})
    with (icu / "vxm_program.csv").open(newline="") as f:
        frames = list(csv.DictReader(f))
        if len(frames) != report["tasks"][0]["vxm_commands"]:
            raise ValueError("linked VXM frame count differs from plan")
        # The serialized VXM store keeps its NVX1 container ID. Verify the
        # decoded instruction set separately from the binary store header.
        if args.independent_gate and (not frames or any(r.get("isa") != "NVX2" for r in frames)):
            raise ValueError("expected native column instructions for the direct gate")
    trace = actual / "runtime.pipeline.csv"
    with trace.open(encoding="utf-8-sig", newline="") as f:
        edges = [r for r in csv.DictReader(f) if r["resource"] in
                 ("C2C.HostInput", "C2C.HostOutput", "Session.Invocation")]
    invocation, = [r for r in edges if r["resource"] == "Session.Invocation"]
    start, end = int(invocation["start"]), int(invocation["end"])
    reads = [r for r in edges if r["resource"] == "C2C.HostOutput"]
    if (not reads or min(int(r["start"]) for r in reads) < end
            or min(int(r["start"]) for r in edges if r["resource"] == "C2C.HostInput") != 0):
        raise ValueError("invalid load or diagnostic readback boundary")
    readback = sum((int(r["end"])-int(r["start"])) *
                   (int(r["inner_count"])*int(r["outer_count"])-int(r["skip_first"])) for r in reads)
    m, k, h = (320, 320, 576) if src["crop"] else (320, 5376, 14336)
    usage = measure_model_compute(actual, end, 2, 320**2, {"w1": m*k*2*h, "w2": m*h*k}, vxm_slots=16)
    for key in ("compute_window", "input_to_output_ready"):
        window = usage[key]
        window["useful_mac"] = usage["logical_macs"] / (window["cycles"] * 4 * 320**2)
    y = np.fromfile(actual / "output0.bin", "<u2").reshape(m, k)
    values = (y.astype("<u4") << 16).view("<f4")
    framework = np.load(out / "bundle/validation/reference_0.npy").view("<u2")
    torch_values = (framework.astype("<u4") << 16).view("<f4").astype("f8")
    if (torch_values.shape != values.shape or not np.isfinite(torch_values).all()
            or not np.isfinite(values).all() or not np.isfinite(expected).all()):
        raise ValueError("invalid FFN output or reference")
    delta = values.astype("f8") - torch_values
    mismatches = int(np.count_nonzero(values.view("<u4") != expected.view("<u4")))
    report.update(status="failed" if mismatches else "passed", output=digest(actual / "output0.bin"),
                  native_mismatches=mismatches, elements=m*k, framework_bit_differences=int((framework != y).sum()),
                  framework_relative_l2=float(np.linalg.norm(delta) / max(np.linalg.norm(torch_values), 1e-30)),
                  framework_max_absolute=float(np.max(np.abs(delta))),
                  native_reference=hashlib.sha256(expected.tobytes()).hexdigest(),
                  trace=digest(trace), invocation=[start, end], diagnostic_readback=readback,
                  linked=digest(image), native_stores=checked, utilization=usage, completed=completed[0])
    (out / "device-audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if mismatches:
        raise ValueError(f"native result not exact: {mismatches} mismatches")
    print(values.size, "native BF16 exact", end, usage["compute_window"]["cycles"], readback)


def run(args):
    torch.set_num_threads(2)
    if args.independent_gate and args.crop:
        raise ValueError("independent gate regression needs the full-width native reference")
    out = args.out.resolve()
    target = args.target_config.resolve()
    config = json.loads(target.read_text(encoding="utf-8-sig"))
    block = config["topology"]["tiles_per_slice"] * config["topology"]["lanes_per_tile"]
    if (block != 320 or config["topology"]["lanes_per_tile"] != 16 or config["mem"]["bytes_per_lane"] != 1
            or config["sxm"]["transpose_architecture"] != "fifo" or config["vxm"]["alus"] != 16
            or config["throughput"]["mxms_per_hemisphere"] != 2):
        raise ValueError("this regression requires the four-MXM 20x16 MAX FIFO configuration")
    suffix = ".exe" if os.name == "nt" else ""
    if args.audit_existing or args.execute:
        return check_execution(args, out, target, config, suffix)
    out.mkdir(parents=True, exist_ok=False)
    build = args.build_dir.resolve() / "compiler"
    opt, compiler = (build / (name + suffix) for name in ("ftlpu_opt", "ftlpu-compile"))
    model, hidden, origin = load_fixture(args.weights, args.input.resolve(), args.crop, block,
                                         args.independent_gate)
    bundle = out / "bundle"
    settings = dict(target_config=target, icu_compression="raw-macro", sxm_architecture="fifo", mxm_execution="ws")
    export_model(model, bundle, example_inputs=(hidden,), backend_tool=opt,
                 backend_pipeline="ftlpu-kernel-to-plan", input_provenance=origin,
                 verify_numerics=True, rtol=0, atol=0, backend_options=settings)
    abi = json.loads((bundle / "bindings.json").read_bytes())
    if [p["kind"] for p in abi["patterns"]] != ["block_linear", "packed_swiglu", "block_linear"]:
        raise ValueError(f"unexpected FFN recognition: {abi['patterns']}")
    x, w1, w2 = abi["operands"]
    if x["kind"] != "USER_INPUT" or any(w["block_size"] != block for w in (w1, w2)):
        raise ValueError("unexpected activation or scale block")
    kernel = (bundle / "bound.kernel.mlir").read_text(encoding="utf8")
    if "ftlpu.experimental_vxm_" in kernel or "ftlpu.projection_consumer_overlap" in kernel:
        raise ValueError("the PyTorch importer must not choose the physical projection strategy")
    if (w1.get("independent_halves", False) != args.independent_gate or w2.get("independent_halves")
            or abi["patterns"][1].get("silu_algorithm") != ("direct_sigmoid" if args.independent_gate else None)):
        raise ValueError("unexpected scale domains or SiLU algorithm")
    plan = (bundle / "backend.mlir").read_text(encoding="utf8")
    for choice in ("independent_scales", "simple_swiglu", "gate_return", "pair_w1", "pipeline", "columns"):
        if ("ftlpu.plan.vxm_" + choice in plan) != args.independent_gate:
            raise ValueError(f"unexpected Plan choice for {choice}")
    if args.independent_gate and "ftlpu.plan.unequal_projection_tails" not in plan:
        raise ValueError("the full-width regression did not select the paired projection tails")
    evidence = dict(source=origin, target=digest(target), compiler=digest(compiler), opt=digest(opt),
                    logical=[digest(bundle / "runtime_arg0.bin"), w1["sha256"], w2["sha256"]],
                    patterns=abi["patterns"], state=[], status="compiled only")
    if args.baseline:
        original = [args.baseline / name for name in (
            ("x.bf16", "upgate.i8", "w2.i8") if args.crop else
            ("ffn.input.bf16", "ffn.w1.weight.i8", "ffn.w2.weight.i8"))]
        logical = [digest(p) for p in original]
        if args.independent_gate:
            if args.reference is None:
                raise ValueError("comparing an independent grid needs --reference and its audit")
            audit = json.loads((args.reference.parent / "audit.json").read_bytes())
            if logical[1] != audit["original"]:
                raise ValueError("unexpected joint-grid baseline")
            logical[1] = audit["independent"]
        if evidence["logical"] != logical:
            raise ValueError("logical operands differ from the original fixture")
    if args.reference:
        reference(args, evidence)
    evidence.update(compile_tasks(compiler, settings, bundle / "bound.kernel.mlir", out / "device"))
    (out / "compile.json").write_text(json.dumps(evidence, indent=2), encoding="utf8")
    print(evidence["tasks"], len(evidence["physical"]), "physical inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "input", "target-config", "build-dir", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="compare logical weight files against an existing case")
    parser.add_argument("--runtime-dir", type=Path, help="matching runner and exporter from an existing build")
    parser.add_argument("--independent-gate", action="store_true",
                        help="quantize Up and Gate separately and request direct FP32 sigmoid SiLU")
    parser.add_argument("--crop", action="store_true", help="use the S320 width 320, hidden 576 regression")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="execute a compiled case and audit it")
    mode.add_argument("--audit-existing", action="store_true", help="audit a completed execution without running it again")
    parser.add_argument("--reference", type=Path, help="full-width independent native reference with audit.json")
    run(parser.parse_args())
