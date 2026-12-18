"""Compare recorded CModel outputs to independent W8 references and the FP32 model."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from import_hf_decoder_layer import SafeTensorFile, quantize_linear
from wan_weight_quantization import quantize, dequantized_nk
from wan_ti2v_block_reference import rope


def ordered_gemm(x, weights, reduction_tile):
    """FP32 sum in K order inside each array tile, then FP32 ACC += tile sum."""
    rows = x.shape[0]
    output = np.zeros((rows, weights.shape[1]), dtype=np.float32)
    # Limit the CPU work buffer while preserving the order of each dot product.
    for first in range(0, rows, 16):
        result = output[first:first + 16]
        term, partial = np.empty_like(result), np.empty_like(result)
        for start in range(0, x.shape[1], reduction_tile):
            partial.fill(0)
            for k in range(start, min(start + reduction_tile, x.shape[1])):
                np.multiply(x[first:first + len(result), k:k+1], weights[k], out=term)
                np.add(partial, term, out=partial)
            np.add(result, partial, out=result)
    return output


def projection_k_page_width(plan, name):
    """Read the reduction boundaries only. The CPU computes every partial independently."""
    for choice in plan.get("strategy_selections", []):
        if choice.get("selected") == "projection_k_pages" and choice.get("node") == name:
            if choice.get("partial_sum_home") == "mxm_accumulator":
                return None
            return choice["reduction_page_width"]
    # Older recorded plans carry the same boundaries in the page node names.
    page = re.compile(re.escape(name) + r"\.kpage(\d+)\.page\d+$")
    cuts = {int(m[1]) for n in plan["nodes"] if (m := page.fullmatch(n["name"]))}
    return min((c for c in cuts if c > 0), default=None)


def ordered_projection(x, weights, tile, page_width=None, *, native_lanes=None):
    """A spilled K page starts a fresh MXM reduction before the FP32 page add."""
    def dot(a, b):
        if native_lanes is None:
            return ordered_gemm(a, b, tile)
        from native_mxm_reference import ordered_native_gemm
        return ordered_native_gemm(a, b, tile, native_lanes)

    if page_width is None or page_width >= x.shape[1]:
        return dot(x, weights)
    if page_width <= 0 or page_width % tile:
        raise ValueError("unaligned W8 reduction page")
    total = None
    for first in range(0, x.shape[1], page_width):
        page = slice(first, first+page_width)
        partial = dot(x[:,page], weights[page])
        total = partial if total is None else total+partial
    return total


def compare(y, ref, rtol, atol):
    if y.shape != ref.shape or not np.isfinite(y).all() or not np.isfinite(ref).all():
        raise ValueError("invalid numerical boundary")
    diff = np.abs(y-ref)
    bad = np.flatnonzero(diff > atol + rtol*np.abs(ref))
    values = [{"index": int(i), "actual": float(y[i]), "reference": float(ref[i])} for i in bad[:8]]
    return dict(relative_l2=float(np.linalg.norm(diff)/max(np.linalg.norm(ref), np.finfo("f4").tiny)),
                max_abs=float(diff.max()), outside_tolerance=len(bad), first_mismatches=values)


def assess(directory, weights_dir, target):
    meta = json.loads((directory / "summary.json").read_text())
    topo = json.loads(target.read_text(encoding="utf-8-sig"))["topology"]
    tile = topo["tiles_per_slice"] * topo["lanes_per_tile"]
    if tile <= 0:
        raise ValueError("invalid MXM reduction width")
    path = weights_dir / "model.safetensors"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["checkpoint_sha256"]:
            raise ValueError("checkpoint differs from run")
    store = SafeTensorFile(path)
    prov = json.loads((weights_dir / "provenance.json").read_text())
    if prov["revision"] != meta["revision"]:
        raise ValueError("checkpoint revision differs from run")
    epsilon = json.loads((weights_dir / "config.json").read_text())["eps"]
    _, rows, heads, width = meta["shape"]
    dim = heads * width
    def bf16(path):
        return (np.fromfile(path, "<u2").astype("u4") << 16).view("f4")
    x = bf16(directory / "activations.bf16").reshape(rows, dim)
    plan_file = directory / "graph_plan.json"
    plan = json.loads(plan_file.read_bytes()) if plan_file.is_file() else {"nodes": []}
    report = dict(endpoint=meta["endpoint"], shape=meta["shape"], reduction_tile=tile,
                  checkpoint_sha256=meta["checkpoint_sha256"], rtol=meta["rtol"], atol=meta["atol"],
                  relative_l2_limit=meta["limit_relative_l2"], outputs={})
    for i, projected in enumerate(meta["outputs"]):
        name = projected["name"]
        attention = meta.get("attention", "self_attn")
        prefix = f'blocks.{prov["layer"]}.{attention}.'
        block = meta.get("weight_scale_block",0)
        q, scale = quantize(store.read(prefix + name + ".weight"),block)
        if not np.array_equal(scale,projected["scale"]) or not np.array_equal(q.ravel(), np.fromfile(directory / (name+".i8"), "i1")):
            raise ValueError("imported weight differs from recorded input: " + name)
        w = dequantized_nk(q,scale,block).T.numpy()
        page_width = projection_k_page_width(plan, attention + "." + name)
        ordered = torch.from_numpy(ordered_projection(x, w, tile, page_width))
        if meta["endpoint"] != "accumulator":
            bias = torch.from_numpy(store.read(prefix + name + ".bias")).bfloat16().float()
            ordered = (ordered + bias).bfloat16().float()
        if meta["endpoint"] == "attention_inputs" and name in ("q","k"):
            gamma = torch.from_numpy(store.read(prefix + "norm_" + name + ".weight"))
            normalized = F.rms_norm(ordered, (dim,), gamma, epsilon)
            ordered = normalized
            if attention == "self_attn":
                split = normalized.reshape(1, rows, heads, width).transpose(1, 2)
                ordered = rope(split, meta["grid"]).transpose(1, 2)
        filename = directory / f"actual.{i}.bin"
        y = bf16(filename) if projected["dtype"] == "bf16" else np.fromfile(filename, "<f4")
        references = {"hardware_order_w8": ordered.contiguous().numpy().reshape(-1),
                      "pytorch_w8": np.fromfile(directory / (name+".expected.f32"), "<f4"),
                      "fp32": np.fromfile(directory / (name+".fp32.f32"), "<f4")}
        item = {which: compare(y, ref, meta["rtol"], meta["atol"]) for which, ref in references.items()}
        item["fp32"] = {key: item["fp32"][key] for key in ("relative_l2", "max_abs")}
        for which in ("hardware_order_w8", "pytorch_w8"):
            errors = item[which]
            errors["passed"] = errors["relative_l2"] <= meta["limit_relative_l2"] and errors["outside_tolerance"] == 0
        item["output_sha256"] = hashlib.sha256(filename.read_bytes()).hexdigest()
        report["outputs"][name] = item
    return report


def apply_acceptance(summary, report, reference):
    summary["acceptance_reference"] = reference
    summary["reference_verdicts"] = {
        which: all(item[which]["passed"] for item in report["outputs"].values())
        for which in ("hardware_order_w8", "pytorch_w8")
    }
    failures = []
    for check in summary["outputs"]:
        scored = report["outputs"][check["name"]]
        errors = scored[reference]
        check.update(relative_l2_w8=errors["relative_l2"], max_abs_w8=errors["max_abs"],
                     outside_tolerance=errors["outside_tolerance"],
                     relative_l2_pytorch_w8=scored["pytorch_w8"]["relative_l2"],
                     relative_l2_fp32=scored["fp32"]["relative_l2"])
        if not errors["passed"]:
            failures.append(check["name"])
    summary["status"] = "failed" if failures else "passed"
    summary.pop("error", None)
    if failures:
        summary["error"] = "W8 output mismatch: " + ", ".join(failures)
    return not failures


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--weights", type=Path, default=root.parent / "outputs/wan2_2_ti2v_5b/block0")
    cli.add_argument("--target", type=Path, default=root.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    cli.add_argument("--accept-recorded", choices=("hardware_order_w8", "pytorch_w8"),
                     help="score a completed hardware run using the chosen reference")
    args = cli.parse_args()
    if args.accept_recorded:
        summary = json.loads((args.run / "summary.json").read_text())
        completed = summary["status"] == "passed" or summary.get("error", "").startswith("W8 output mismatch:")
        if not completed or summary.get("runtime", {}).get("host_operations") != 0:
            cli.error("a finished device run with recorded runtime counters is required")
        image = args.run / "test.ftlpu"
        artifacts = ["actual.runtime.ftlpu", "runtime.pipeline.csv", "runtime_icu_programs/index.csv",
                     *(f"actual.{i}.bin" for i in range(len(summary["outputs"])))]
        if any(not (args.run / a).is_file() or (args.run / a).stat().st_mtime_ns < image.stat().st_mtime_ns
               for a in artifacts):
            cli.error("runtime artifacts are missing or predate the compiled image")
    torch.set_num_threads(4)
    with torch.inference_mode():
        report = assess(args.run, args.weights, args.target)
    (args.run / "numerical_report.json").write_text(json.dumps(report, indent=2))
    if args.accept_recorded:
        passed = apply_acceptance(summary, report, args.accept_recorded)
        (args.run / "summary.json").write_text(json.dumps(summary, indent=2))
        raise SystemExit(0 if passed else 1)
