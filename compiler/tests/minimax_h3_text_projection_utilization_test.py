"""Official H3 encoder Q projection from a recorded RMSNorm device boundary."""
import argparse
import json
from pathlib import Path
import sys
import subprocess

import numpy as np
import torch

from minimax_h3_text_encoder_qkv_test import (
    REVISION, Graph, SafeTensorFile, bf16_bits, file_hash, normalized, quantize,
    scale_attributes, recorded_metrics, save_summary, compare)
from lpu32_trace_utilization import measure_model_compute, net_mxm_budget


def compare_projection_runs(folder, other, tile, units):
    """Recheck a saved baseline, including the final partial N group."""
    before = json.loads((other / "summary.json").read_bytes())
    after = json.loads((folder / "summary.json").read_bytes())
    keys = ("revision", "target_sha256", "weight_sha256", "input_sha256",
            "precision", "shape", "input_token_ids", "subset_sha256")
    if other.resolve() == folder.resolve() or any(before[key] != after[key] for key in keys):
        raise ValueError("expected a different run of the same projection")
    for path, saved in ((other, before), (folder, after)):
        if (saved["status"] != "passed" or saved["runtime"]["host_operations"]
                or file_hash(path/"actual.0.bin") != saved["output_sha256"]
                or file_hash(path/"test.ftlpu") != saved["image_sha256"]):
            raise ValueError(f"invalid projection evidence in {path}")
    a, b = [np.fromfile(path / "actual.0.bin", "<u2").reshape(after["shape"])
            for path in (other, folder)]
    width = units * tile
    blocks = [{"column": i, "columns": min(width, a.shape[1] - i),
               "different_bf16": int(np.count_nonzero(a[:, i:i+width] != b[:, i:i+width]))}
              for i in range(0, a.shape[1], width)]
    elapsed = lambda r: r["runtime"]["output_ready_cycle"]
    net = lambda r: r["compute_utilization"]["compute_window"]["cycles"]
    result = dict(baseline=other.as_posix(), blocks=blocks,
                  total_cycle_delta=elapsed(after)-elapsed(before),
                  net_cycle_delta=net(after)-net(before))
    print(json.dumps(result))
    if any(block["different_bf16"] for block in blocks):
        raise ValueError("projection scheduling changed BF16 output")


def run(args, report):
    out = args.out.resolve()
    target = json.loads(args.target.read_text(encoding="utf-8-sig"))
    tile = target["topology"]["tiles_per_slice"] * target["topology"]["lanes_per_tile"]
    source = json.loads((args.norm / "summary.json").read_bytes())
    prov = json.loads((args.weights / "provenance.json").read_bytes())
    ids = list(range(320))
    if (prov["repo"] != "MiniMaxAI/MiniMax-H3" or source["status"] != "passed"
            or source["revision"] != REVISION or prov["revision"] != REVISION
            or source["input_token_ids"] != ids or prov["embedding_token_ids"][:320] != ids
            or prov["layer_prefix"] != "model.language_model.layers.0"
            or source["target_sha256"] != file_hash(args.target) or tile != 320):
        raise ValueError("expected the H3 official S320 layer-0 MAX fixture")
    for name, key in [("config.json", "config_sha256"), ("model.safetensors", "subset_sha256")]:
        if file_hash(args.weights / name) != prov[key]:
            raise ValueError("checkpoint changed")
    store = SafeTensorFile(args.weights / "model.safetensors")
    prefix = prov["layer_prefix"] + "."
    cfg = json.loads((args.weights / "config.json").read_bytes())["text_config"]
    x = np.fromfile(args.norm / "actual.0.bin", "<u2").reshape(320, 5120)
    embedding = store.read("model.language_model.embed_tokens.weight")[:320]
    gamma = store.read(prefix + "input_layernorm.weight")
    reference = normalized(embedding, gamma, cfg["rms_norm_eps"], tile)
    if not np.array_equal(x, bf16_bits(reference)):
        raise ValueError("RMSNorm readback differs from official BF16 reference")
    w = store.read(prefix + "self_attn.q_proj.weight")
    n = args.heads * cfg["head_dim"]
    if not 0 < n <= w.shape[0]:
        raise ValueError("invalid query head count")
    w = w[:n].copy()
    codes, scales = quantize(w, tile)
    graph = Graph(out, verify_existing=args.verify_existing)
    activ = graph.constant("norm", x, "bf16")
    weight = graph.constant("q_proj.weight", codes, "i8")
    attrs = f'm=320:i64,k=5120:i64,n={n}:i64,unit="MXM",' + scale_attributes(scales)
    acc = graph.op("q_proj", "matmul", [activ, weight], attrs, [320,n], "f32")
    result = graph.op("q.bf16", "vector_alu", [acc,acc],
                      'kind="cast",use_immediate=true,immediate=0.0:f32,reduce=false', [320,n], "bf16")
    graph.save([result])
    report.update(phase="compile", target_sha256=file_hash(args.target), revision=REVISION,
                  subset_sha256=prov["subset_sha256"], input_sha256=file_hash(args.norm / "actual.0.bin"),
                  weight_sha256=file_hash(out / "q_proj.weight.i8"), shape=[320,n],
                  input_token_ids=ids, persistent_state=[], precision="W8A16, FP32 accumulation, BF16 output")
    if args.verify_existing:
        saved = json.loads((out / "summary.json").read_bytes())
        keys = ("target_sha256", "weight_sha256", "input_sha256", "shape", "revision", "subset_sha256")
        kernel = (out / "kernel.mlir").read_text(encoding="utf8")
        if (saved.get("status") != "passed" or any(saved[k] != report[k] for k in keys)
                or saved["image_sha256"] != file_hash(out / "test.ftlpu")
                or saved["output_sha256"] != file_hash(out / "actual.0.bin")
                or ("ftlpu.resident_projection_chain=true" in kernel) != args.resident_k
                or ("ftlpu.native_output_pieces=true" in kernel) != (args.output_pieces or args.resident_k)):
            raise ValueError("mismatched artifacts or compiler policy")
    else:
        save_summary(out, report)

    def invoke(area, name, log, *params):
        exe = args.build.resolve() / area / (name + (".exe" if sys.platform == "win32" else ""))
        with (out / log).open("wb") as f:
            subprocess.run([exe, *params], cwd=out, stdout=f, stderr=subprocess.STDOUT, check=True)

    if not args.verify_existing:
        invoke("compiler", "ftlpu-graph-compile", "import.log", "--input", "graph.json",
               "--emit-kernel", "--output", "kernel.mlir")
        if args.output_pieces or args.resident_k:
            path = out / "kernel.mlir"
            kernel = path.read_text(encoding="utf8")
            if not kernel.startswith("module {"):
                raise ValueError("expected plain Kernel module")
            policies = "ftlpu.native_output_pieces=true"
            if args.resident_k:
                policies += ",ftlpu.resident_projection_chain=true"
            path.write_text(kernel.replace("module {", "module attributes {" + policies + "} {", 1),
                            encoding="utf8")
        common = ["--input-stage","kernel","--input","kernel.mlir","--target-config",args.target.resolve(),
                  "--sxm-architecture","fifo","--icu-compression","raw-macro"]
        invoke("compiler", "ftlpu-compile", "plan.log", *common, "--emit-plan", "--output", "plan.mlir")
        invoke("compiler", "ftlpu-compile", "compile.log", *common, "--input-plan", "plan.mlir",
               "--verify-icu-issues","--output","test.ftlpu")
        if args.resident_k and "resident_k_chain = true" not in (out/"plan.mlir").read_text(encoding="utf8"):
            raise ValueError("No compatible resident K chain selected")
        report.update(phase="execute", image_sha256=file_hash(out/"test.ftlpu"))
        save_summary(out, report)
        invoke("runtime", "compiled_stage_file_runner", "compiled_stage_file_runner.log",
               "test.ftlpu", "inputs.txt", "actual", "runtime.pipeline.csv")
        invoke("runtime", "ftlpu_icu_program_export", "icu.log", "actual.runtime.ftlpu",
               "runtime_icu_programs", "--pre-execution-dir", "actual.pre_execution", "--compute-imem-segments")
    report.update(phase="reference", image_sha256=file_hash(out/"test.ftlpu"))
    runtime = recorded_metrics(args.target, out, f"H3 encoder Q projection S320, {args.heads} heads")
    usage = measure_model_compute(out, runtime["output_ready_cycle"], target["throughput"]["mxms_per_hemisphere"],
                                  tile*tile, {"q":320*5120*n})
    report.update(runtime=runtime, compute_utilization=usage, output_sha256=file_hash(out/"actual.0.bin"))
    if not args.verify_existing:
        save_summary(out, report)
    verify(out, report, x, w, codes, scales, tile)


def verify(out, report, x, w, codes, scales, tile):
    from wan_pre_ffn_test import hardware_linear
    tx = torch.from_numpy((x.astype("<u4") << 16).view("<f4"))
    actual = (np.fromfile(out/"actual.0.bin","<u2").astype("<u4") << 16).view("<f4")
    hw = hardware_linear(tx, (codes, scales, np.zeros(len(w), np.float32)), tile, w.shape[1])
    ref = hw.numpy().ravel()
    if actual.shape != ref.shape:
        raise ValueError("invalid BF16 output extent")
    group = tile * report["compute_utilization"]["mxm_count"]
    tail = len(w) % group
    if tail:
        observed = actual.reshape(len(x), -1)[:, -tail:].ravel()
        expected = ref.reshape(len(x), -1)[:, -tail:].ravel()
        report.update(tail_columns=tail, tail_hardware_order=compare(observed, expected, .008, 2e-5))
    report.update(hardware_order=compare(actual, ref, .008, 2e-5),
                  bit_differences=int(np.count_nonzero(actual.view("<u4") != ref.view("<u4"))),
                  checkpoint_fp32=compare(actual, (tx.numpy() @ w.T).ravel(), .008, 2e-5))
    if (not np.isfinite(actual).all() or report["hardware_order"]["outside_tolerance"]
            or report["hardware_order"]["relative_l2"] > .001 or report["runtime"]["host_operations"]):
        raise ValueError("Q projection hardware-order mismatch")
    report.update(status="passed", phase="verified", **net_mxm_budget(report["compute_utilization"], 85))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ["weights", "norm", "target", "out"]:
        cli.add_argument("--" + field, required=True, type=Path)
    cli.add_argument("--build", type=Path, default=Path("build-max"))
    cli.add_argument("--heads", type=int, default=10)
    cli.add_argument("--output-pieces", action="store_true", help="allow the compiler to export planar pieces")
    cli.add_argument("--resident-k", action="store_true", help="request joint weight readiness for compatible planar K pages")
    cli.add_argument("--require-target", action="store_true", help="fail the test if net MXM utilization is below 85%")
    cli.add_argument("--compare-to", type=Path, help="verify identical BF16 blocks against a saved baseline")
    cli.add_argument("--verify-existing", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(command=sys.argv, status="running", phase="inputs")
    try:
        run(args, report)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        if not args.verify_existing:
            save_summary(args.out, report)
    if args.verify_existing:
        print(json.dumps({key: report[key] for key in ("status", "meets_net_target", "max_net_cycles",
                                                       "excess_net_cycles", "net_useful_mac_utilization")}))
    if args.verify_existing and "tail_columns" in report:
        print(json.dumps({"tail_columns": report["tail_columns"], "tail_hardware_order": report["tail_hardware_order"]}))
    if args.compare_to:
        usage = report["compute_utilization"]
        compare_projection_runs(args.out, args.compare_to, int(usage["macs_per_mxm_cycle"]**.5), usage["mxm_count"])
    if args.require_target and not report["meets_net_target"]:
        sys.exit(f"Net MXM utilization below 85%, {report['excess_net_cycles']} cycles over budget")
