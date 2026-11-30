"""Run only the official Wan FFN on a recorded pre-FFN CModel output."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wan_pre_ffn_test import Graph, hardware_gelu, hardware_linear, projection_k_page_width
from wan_qkv_runtime_test import ROOT, SafeTensorFile, bf16_bits, execute_graph, quantize_linear
from wan_qkv_numeric_report import compare
from wan_weight_quantization import quantize, dequantized_nk


def run(args):
    prefix = json.loads((args.prefix / "summary.json").read_text())
    provenance = json.loads((args.weights / "provenance.json").read_text())
    if prefix["status"] != "passed" or prefix["endpoint"] != "ffn_input":
        raise ValueError("expected a verified pre-FFN CModel recording")
    checkpoint = args.weights / "model.safetensors"
    with checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if (checkpoint_hash != prefix["checkpoint_sha256"] or prefix["revision"] != provenance["revision"]
            or prefix["layer"] != provenance["layer"]):
        raise ValueError("FFN checkpoint differs from prefix checkpoint")
    batch, tokens, dim = prefix["shape"]
    if batch != 1:
        raise ValueError("the FFN recording must have batch size 1")
    input_file = args.prefix / "actual.0.bin"
    x = torch.from_numpy(np.fromfile(input_file, "<f4").reshape(tokens, dim))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    graph = Graph(out)
    store = SafeTensorFile(checkpoint)
    parameters = {}
    fp32 = x
    pytorch_w8 = x
    for name in ("ffn.0", "ffn.2"):
        key = f'blocks.{prefix["layer"]}.{name}'
        weight = store.read(key + ".weight")
        bias = store.read(key + ".bias")
        q, scale = quantize(weight,args.weight_scale_block)
        parameters[name] = q, scale, bias
        fp32 = F.linear(fp32, torch.from_numpy(weight), torch.from_numpy(bias))
        w8 = dequantized_nk(q,scale,args.weight_scale_block)
        pytorch_w8 = F.linear(pytorch_w8.bfloat16().float(), w8, torch.from_numpy(bias).bfloat16().float()).bfloat16().float()
        if name == "ffn.0":
            fp32 = F.gelu(fp32, approximate="tanh")
            pytorch_w8 = F.gelu(pytorch_w8, approximate="tanh")
    activation = graph.constant("ffn.input", bf16_bits(x.numpy()), "bf16")
    graph.save([graph.ffn(activation, lambda name, value: graph.linear(name, value, parameters[name]))],
               projection_consumer_overlap=args.projection_consumer_overlap)
    summary = dict(status="running", scope="standalone up projection, tanh GELU, down projection with bias",
                   model=prefix["model"], layer=prefix["layer"], revision=prefix["revision"],
                   checkpoint_sha256=checkpoint_hash, shape=prefix["shape"], endpoint="ffn.2.bias",
                   input_file=str(input_file.resolve()), input_sha256=hashlib.sha256(input_file.read_bytes()).hexdigest(),
                   output_dtype="bf16", persistent_state=[], rtol=.008, atol=2e-5, limit_relative_l2=.001)
    summary_file = out / "summary.json"
    summary["weight_scale_block"]=args.weight_scale_block
    summary_file.write_text(json.dumps(summary, indent=2))
    try:
        summary["runtime"] = execute_graph(args.build, args.target, out, f"Wan FFN only, {tokens} tokens", progress=True)
        topology = json.loads(args.target.read_text(encoding="utf-8-sig"))["topology"]
        tile = topology["tiles_per_slice"] * topology["lanes_per_tile"]
        plan = json.loads((out / "graph_plan.json").read_text())
        capacity = plan["weight_slot_rows"] // (tile // len(plan["weight_slot_slices"])) * tile
        units=json.loads(args.target.read_text(encoding="utf-8-sig"))["throughput"]["mxms_per_hemisphere"]
        up = hardware_linear(x, parameters["ffn.0"], tile, capacity, units, projection_k_page_width(plan,"ffn.0"))
        expected = hardware_linear(hardware_gelu(up), parameters["ffn.2"], tile, capacity, units,
                                   projection_k_page_width(plan,"ffn.2"))
        data = np.fromfile(out / "actual.0.bin", "<u2")
        actual = (data.astype("<u4") << 16).view("<f4")
        for key, reference in (("hardware_order_w8", expected), ("pytorch_w8", pytorch_w8), ("fp32", fp32)):
            summary[key] = compare(actual, reference.numpy().ravel(), summary["rtol"], summary["atol"])
        errors = summary["hardware_order_w8"]
        if errors["outside_tolerance"] or errors["relative_l2"] > summary["limit_relative_l2"]:
            raise ValueError("FFN output differs from independent hardware-order reference")
        summary["status"] = "passed"
    except Exception as error:
        summary.update(status="failed", error=str(error))
        raise
    finally:
        summary_file.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prefix", type=Path, required=True, help="Verified pre-FFN CModel result directory")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--projection-consumer-overlap", action="store_true")
    cli.add_argument("--weight-scale-block",type=int,choices=(0,320),default=320)
    cli.add_argument("--weights", type=Path, default=ROOT.parent / "outputs/wan2_2_ti2v_5b/block0")
    cli.add_argument("--build", type=Path, default=ROOT / "build-max")
    cli.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    torch.set_num_threads(4)
    with torch.inference_mode():
        run(cli.parse_args())
