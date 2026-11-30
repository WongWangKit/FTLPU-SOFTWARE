"""Test H3 block attention input operators on MAX, with official weights and seeded boundary inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from wan_pre_ffn_test import (Graph, ROOT, SafeTensorFile, bf16_bits, compare, execute_graph,
                              ordered_projection, projection_k_page_width, recorded_metrics)
from wan_weight_quantization import dequantized_nk, quantize, scale_attributes
from wan_hardware_reference import normalized
sys.path.insert(0, str(ROOT / "tools"))
from lpu32_trace_utilization import measure_model_compute


def record_h3_utilization(out, target, runtime, nodes):
    """Count dense MACs from logical tensor shapes, before compiler padding or K paging."""
    work = {}
    for node in nodes:
        if '"ftlpu.kernel.matmul"' in node["kernel"]:
            m, k = node["inputs"][0]["shape"]
            rhs_k, n = node["inputs"][1]["shape"]
            if k != rhs_k or node["outputs"][0]["shape"] != [m, n]:
                raise ValueError("inconsistent projection shape: " + node["name"])
            work[node["name"]] = m * k * n
        elif '"ftlpu.kernel.flash_attention"' in node["kernel"]:
            batch, queries, heads, width = node["inputs"][0]["shape"]
            keys = node["inputs"][1]["shape"][1]
            value_width = node["inputs"][2]["shape"][-1]
            if "causal=false" not in node["kernel"]:
                raise ValueError("H3 MAC accounting expects full noncausal attention")
            pairs = batch * heads * queries * keys
            work[node["name"] + ".qk"] = pairs * width
            work[node["name"] + ".pv"] = pairs * value_width
    topo, throughput = target["topology"], target["throughput"]
    word = topo["tiles_per_slice"] * topo["lanes_per_tile"] * target["mem"]["bytes_per_lane"]
    macs_per_cycle = throughput.get("mxm_rows", word) * throughput.get("mxm_columns", word)
    usage = measure_model_compute(out, runtime["output_ready_cycle"], throughput["mxms_per_hemisphere"],
                                  macs_per_cycle, work)
    (out / "fu_utilization.json").write_text(json.dumps(usage, indent=2) + "\n")
    return usage


def file_hash(path):
    with path.open("rb") as src:
        digest = hashlib.sha256()
        for block in iter(lambda: src.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def fixture(directory):
    prov = json.loads((directory / "provenance.json").read_text())
    cfg = json.loads((directory / "config.json").read_text())
    store = SafeTensorFile(directory / "model.safetensors")
    if (prov["repo"] != "MiniMaxAI/MiniMax-H3"
            or cfg["_class_name"] != "MiniMaxH3Transformer3DModel"
            or file_hash(store.path) != prov["subset_sha256"]
            or file_hash(directory / "config.json") != prov["config_sha256"]):
        raise ValueError("H3 checkpoint provenance or content hash mismatch")
    prefix = f'transformer_blocks.{prov["layer"]}.attn.'
    heads, width = cfg["num_attention_heads"], cfg["attention_head_dim"]
    for name in ("norm_q", "norm_k", "to_q", "to_k", "to_v"):
        key = prefix + name + ".weight"
        shape = [width] if name.startswith("norm") else [heads * width, cfg["hidden_size"]]
        if (store.header[key]["shape"] != shape or store.header[key]["dtype"] != "BF16"
                or not prov["tensors"][key]["file"].startswith("transformer/")):
            raise ValueError("unexpected FL2VA source or geometry for " + key)
    return cfg, prov, lambda name: store.read(prefix + name + ".weight")


def projection_reference(out, directory, seed, tokens):
    cfg, prov, weight = fixture(directory)
    rng = np.random.default_rng(seed)
    shape = (tokens, cfg["hidden_size"])
    x = torch.from_numpy(rng.standard_normal(shape, dtype="float32")).bfloat16().float()
    values = {}
    for tag in ("q", "k", "v"):
        w = weight("to_" + tag)
        codes, scales = quantize(w, 320)
        exact = F.linear(x, torch.from_numpy(w)).numpy().ravel()
        approximate = F.linear(x, dequantized_nk(codes, scales, 320)).numpy().ravel()
        values[tag] = {"relative_l2": float(np.linalg.norm(approximate-exact)/np.linalg.norm(exact)),
                       "elements": exact.size}
    record = dict(scope="CPU quantization comparison on seeded boundary input", seed=seed, tokens=tokens,
                  block_size=320, revision=prov["revision"], checkpoint_sha256=prov["subset_sha256"],
                  pytorch_w8_vs_checkpoint_fp32=values)
    temp = out / "cpu_reference.tmp"
    temp.write_text(json.dumps(record, indent=2))
    temp.replace(out / "cpu_reference.json")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", required=True, choices=("head_norm", "q", "qkv"))
    cli.add_argument("--tokens", type=int, default=8)
    cli.add_argument("--q-columns", type=int, help="test complete leading output tiles of the official Q matrix")
    cli.add_argument("--seed", type=int, default=20261126)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--reference-only", action="store_true", help="measure Q/K/V quantization on CPU independently of CModel")
    mode.add_argument("--score-existing", action="store_true", help="verify the fixture and rescore recorded CModel outputs")
    mode.add_argument("--compile-only", action="store_true", help="verify raw-macro issues and stop before CModel execution")
    cli.add_argument("--weights", type=Path, default=ROOT.parent / "outputs/minimax_h3_fl2va/block0_qkv")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    cli.add_argument("--build", type=Path, default=ROOT / "build-max")
    args = cli.parse_args()
    if args.tokens <= 0:
        cli.error("--tokens must be positive")
    if args.q_columns is not None and (args.case != "q" or args.q_columns <= 0):
        cli.error("--q-columns requires --case q and a positive output width")
    case_name = args.case if args.q_columns is None else f"q_n{args.q_columns}"
    result_name = f"{case_name}_s{args.tokens}" + ("_compile" if args.compile_only else "")
    out = (args.out or ROOT / "results/minimax_h3_fl2va_lpu_max" / result_name).resolve()
    out.mkdir(exist_ok=True, parents=True)
    if args.reference_only:
        if args.case != "qkv":
            cli.error("--reference-only compares W8 projection weights and requires --case qkv")
        projection_reference(out, args.weights, args.seed, args.tokens)
        return
    report = dict(status="running", case=args.case, tokens=args.tokens, seed=args.seed,
                  inputs="seeded BF16 operator boundary", persistent_state=[], checks={},
                  rtol=.008, atol=2e-5, relative_l2_limit=.001)
    def save():
        temp = out / "summary.tmp"
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(out / "summary.json")
    save()
    try:
        cfg, prov, weight = fixture(args.weights)
        heads, width, dim = cfg["num_attention_heads"], cfg["attention_head_dim"], cfg["hidden_size"]
        target = json.loads(args.target.read_text(encoding="utf-8-sig"))
        tile = target["topology"]["tiles_per_slice"] * target["topology"]["lanes_per_tile"]
        if tile != 320 or target["throughput"]["mxms_per_hemisphere"] != 2:
            raise ValueError("this acceptance profile requires LPU-MAX with 320 lanes and four MXMs")
        columns = args.q_columns or heads * width
        if columns != heads * width and (columns > heads * width or columns % tile):
            raise ValueError("a Q prefix must end on an official W8 scale block boundary")
        report.update(repository=prov["repo"], revision=prov["revision"], checkpoint_sha256=prov["subset_sha256"],
                      config_sha256=prov["config_sha256"], target_sha256=file_hash(args.target),
                      layer=prov["layer"], heads=heads, head_dim=width, hidden=dim)
        graph = Graph(out,args.score_existing)
        rng = np.random.default_rng(args.seed)
        def random_bf16(shape):
            arr = torch.from_numpy(rng.standard_normal(shape, dtype="float32")).bfloat16().float().numpy()
            return arr
        outputs = []
        fields = {}
        if args.case == "head_norm":
            eps = cfg["qk_norm_eps"]
            for tag in ("q", "k"):
                # Each contiguous row is one head of one token.
                x = random_bf16((args.tokens * heads, width))
                gamma = weight("norm_" + tag)
                a = graph.constant(tag, bf16_bits(x), "bf16")
                g = graph.constant(tag + "_gamma", gamma, "f32")
                outputs.append(graph.op(tag + "_per_head", "rms_norm", [a, g],
                                        f"axis=-1:i64,epsilon={eps:.9e}:f32", x.shape, "f32"))
                fields[tag] = (x, gamma)
        else:
            report["projection_output_columns"] = columns
            x = random_bf16((args.tokens, dim))
            a = graph.constant("hidden", bf16_bits(x), "bf16")
            for tag in (("q",) if args.case == "q" else ("q", "k", "v")):
                codes, scales = quantize(weight("to_" + tag)[:columns], tile)
                w = graph.constant(tag, codes, "i8")
                attrs = f'm={args.tokens}:i64,k={dim}:i64,n={columns}:i64,unit="MXM",'+scale_attributes(scales)
                outputs.append(graph.op("to_" + tag, "matmul", [a, w], attrs, [args.tokens, columns], "f32"))
                fields[tag] = scales
        graph.save(outputs)
        save()
        title = "MiniMax H3 " + args.case
        if args.compile_only:
            execute_graph(args.build, args.target, out, title, progress=True, compile_only=True)
            report["status"] = "compiled"
            return
        report["runtime"] = (recorded_metrics(args.target,out,title) if args.score_existing else
                             execute_graph(args.build,args.target,out,title,progress=True))
        plan = json.loads((out/"graph_plan.json").read_bytes())
        report["compute_utilization"] = record_h3_utilization(out, target, report["runtime"], graph.nodes)
        for i, (tag, field) in enumerate(fields.items()):
            device = np.fromfile(out / f"actual.{i}.bin", "<f4")
            if args.case == "head_norm":
                x, gamma = field
                expected = normalized(x, gamma, eps, tile)
                reference = F.rms_norm(torch.from_numpy(x), (width,), torch.from_numpy(gamma), eps).numpy()
                checkpoint_reference = reference
            else:
                w = weight("to_" + tag)[:columns]
                codes = np.fromfile(out / (tag + ".i8"), "i1").reshape(dim, columns)
                dequant = dequantized_nk(codes, field, tile)
                expected = ordered_projection(x,dequant.T.numpy(),tile,projection_k_page_width(plan,"to_"+tag))
                reference = F.linear(torch.from_numpy(x), dequant).numpy()
                checkpoint_reference = F.linear(torch.from_numpy(x), torch.from_numpy(w)).numpy()
            def score(ref):
                return compare(device, ref.ravel(), report["rtol"], report["atol"])
            result = dict(name=tag, elements=device.size, hardware=score(expected),
                          pytorch_same_precision=score(reference), checkpoint_fp32=score(checkpoint_reference))
            report["checks"][tag] = result
        if any(c["hardware"]["relative_l2"] > report["relative_l2_limit"] or
               c["hardware"]["outside_tolerance"] for c in report["checks"].values()):
            raise ValueError("output exceeds predeclared tolerance against the hardware-order reference")
        report["status"] = "passed"
    except Exception as err:
        report.update(status="failed", error=str(err))
        raise
    finally:
        save()


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        main()
