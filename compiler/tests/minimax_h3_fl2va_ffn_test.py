"""Rescore pre-frontend H3 FFN archives and provide independent CPU references.

New compilations and executions belong to frontend_h3_ffn_test.py.
Rescoring updates rescore.json, fu_utilization.json and, if stale, pipeline.html
inside --out. It never invokes a compiler or device.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from minimax_h3_attention_input_test import file_hash, record_h3_utilization
from minimax_h3_packed_swiglu import hardware_swiglu
from wan_pre_ffn_test import ROOT, SafeTensorFile, bf16_bits, compare, ordered_projection
from wan_qkv_numeric_report import projection_k_page_width
from wan_qkv_runtime_test import recorded_metrics
from wan_weight_quantization import dequantized_nk, quantize


class Projection:
    """Read/quantize aligned output stripes to bound the CPU reference working set."""
    def __init__(self, store, key, shape, tile):
        meta = store.header[key]
        if meta["dtype"] != "BF16" or tuple(meta["shape"]) != shape:
            raise ValueError(f"invalid checkpoint tensor {key}")
        self.tile = tile
        self.bits = np.memmap(store.path, "<u2", "r",
                              offset=store.data_base + meta["data_offsets"][0], shape=shape)

    def stripes(self):
        for start in range(0, len(self.bits), self.tile):
            weight = (self.bits[start:start+self.tile].astype("<u4") << 16).view("<f4")
            codes, scales = quantize(weight, self.tile)
            yield start, weight, codes, scales

    def verify_recorded(self, node, path, tokens):
        n, k = self.bits.shape
        kernel = node["kernel"]
        dims = [int(re.search(fr"\b{key}=(\d+):i64", kernel)[1]) for key in "mkn"]
        if ('"ftlpu.kernel.matmul"' not in kernel or dims != [tokens, k, n]
                or path.stat().st_size != k*n or node["outputs"][0]["shape"] != [tokens, n]):
            raise ValueError("unexpected archived projection " + node["name"])
        saved = np.memmap(path, dtype="i1", mode="r", shape=(k, n))
        scales = []
        for start, _, stripe, scale in self.stripes():
            np.testing.assert_array_equal(saved[:, start:start+stripe.shape[1]], stripe)
            scales.extend(scale.ravel())
        attrs = re.search(r"rhs_block_scales=array<f32:\s*([^>]+)>", kernel)
        if not attrs:
            raise ValueError("missing archived block scales")
        np.testing.assert_array_equal(np.fromstring(attrs[1], dtype="<f4", sep=","), scales)

    def reference(self, inputs, page, native_lanes=None):
        hw, w8, fp = inputs
        result = [[] for _ in inputs]
        for _, weight, codes, scales in self.stripes():
            w = dequantized_nk(codes, scales, self.tile)
            matrix = w.T.contiguous().numpy()
            acc = ordered_projection(hw.numpy(), matrix, self.tile, page, native_lanes=native_lanes)
            result[0].append(torch.from_numpy(acc).bfloat16().float())
            result[1].append(F.linear(w8, w).bfloat16().float())
            result[2].append(F.linear(fp, torch.from_numpy(weight)))
        return [torch.cat(parts, dim=1) for parts in result]


def verify_archive(out, x, first, last):
    """Read the original graph and compare every external constant with its source."""
    archive = json.loads((out / "graph.json").read_bytes())
    nodes = archive["nodes"]
    constants = archive["constants"]
    if (archive["format"] != "ftlpu.logical-kernel-graph.v1" or len(nodes) != 13 or
            len(constants) != 3 or archive["outputs"] != [
                dict(node=12, output=0, shape=list(x.shape), dtype="bf16")]):
        raise ValueError("unexpected archived FFN signature")
    for value, name in zip(constants, ("ffn.input.bf16", "ffn.w1.weight.i8", "ffn.w2.weight.i8")):
        if Path(value["file"]).resolve() != out / name:
            raise ValueError("unexpected archived constant " + name)
    np.testing.assert_array_equal(np.fromfile(out / "ffn.input.bf16", "<u2"), bf16_bits(x.numpy()).ravel())
    for idx, node in enumerate(nodes):
        for inp in node["inputs"]:
            if "constant" in inp:
                value = constants[inp["constant"]]
            elif 0 <= inp["node"] < idx and inp["output"] == 0:
                value = nodes[inp["node"]]["outputs"][0]
            else:
                raise ValueError("invalid archived operand")
            if any(inp[k] != value[k] for k in ("shape", "dtype")):
                raise ValueError("archived operand changed")
    for idx, layer, key, weight in ((0, first, "ffn.w1", 1), (11, last, "ffn.w2", 2)):
        if nodes[idx]["name"] != key or nodes[idx]["inputs"][1].get("constant") != weight:
            raise ValueError("wrong archived weight for " + key)
        layer.verify_recorded(nodes[idx], out / (key + ".weight.i8"), x.shape[0])
    if (nodes[0]["inputs"][0].get("constant") != 0 or
            [tuple(v.get("node") for v in node["inputs"] if "node" in v) for node in nodes[1:]] !=
            [(0, 0), (1,), (2,), (3,), (4,), (5,), (4,), (7,), (8, 8), (9, 6), (10,), (11, 11)]):
        raise ValueError("archived FFN dataflow changed")
    for node, marker in zip(nodes, ('"ftlpu.kernel.matmul"', 'kind="cast"', '"ftlpu.kernel.reshape"',
                                  "permutation=array<i64: 1,0,2>", '"ftlpu.kernel.reshape"',
                                  "offset=0:i64", '"ftlpu.kernel.reshape"', "offset=1:i64",
                                  '"ftlpu.kernel.reshape"', 'kind="silu"', 'kind="multiply"',
                                  '"ftlpu.kernel.matmul"', 'kind="cast"')):
        if marker not in node["kernel"]:
            raise ValueError("unexpected archived operation " + node["name"])
    return nodes


def rescore(args):
    out = args.out.resolve()
    if not out.is_dir():
        raise ValueError("expected an existing FFN archive")
    weights = args.weights
    prov = json.loads((weights/"provenance.json").read_bytes())
    cfg = json.loads((weights/"config.json").read_bytes())
    checkpoint = weights/"model.safetensors"
    if (prov["repo"] != "MiniMaxAI/MiniMax-H3" or prov["layer"] != 0 or
        cfg.get("_class_name") != "MiniMaxH3Transformer3DModel" or
        prov["revision"] != "12253298adb81e36757eabebb81d2ba1c0cc70cc" or
        prov["config_sha256"] != file_hash(weights/"config.json") or prov["subset_sha256"] != file_hash(checkpoint)):
        raise ValueError("FFN checkpoint differs from the official attention fixture")
    target = json.loads(args.target.read_text(encoding="utf-8-sig"))
    tile = target["topology"]["tiles_per_slice"] * target["topology"]["lanes_per_tile"]
    if tile != 320 or target["throughput"]["mxms_per_hemisphere"] != 2:
        raise ValueError("expected the four-MXM LPU-Max")
    width, inner = cfg["hidden_size"], cfg["ffn_dim"]
    shape = (args.tokens, width)
    if args.input:
        x = torch.from_numpy((np.fromfile(args.input, "<u2").astype("<u4") << 16).view("<f4").reshape(shape))
    else:
        x = torch.from_numpy(np.random.default_rng(args.seed).standard_normal(shape, dtype=np.float32)).bfloat16().float()
    if not torch.isfinite(x).all():
        raise ValueError("non-finite FFN boundary")
    report = dict(status="running", scope="DiT block 0 feed-forward, modulated input through down projection",
                  revision=prov["revision"], checkpoint_sha256=prov["subset_sha256"], target_sha256=file_hash(args.target),
                  input=str(args.input) if args.input else "seeded BF16 boundary", seed=None if args.input else args.seed,
                  shape=shape, inner=inner, persistent_state=[], weight_scale_block=tile,
                  compiler_entry="rescored recorded device execution", rtol=.008, atol=.00002, limit_relative_l2=.001)
    def save():
        destination = out / "rescore.json"
        path = destination.with_suffix(".tmp")
        path.write_text(json.dumps(report, indent=2), encoding="utf8")
        path.replace(destination)

    save()

    try:
        store = SafeTensorFile(checkpoint)
        prefix = "transformer_blocks.0.ff."
        first = Projection(store, prefix+"net.0.proj.weight", (2*inner, width), tile)
        last = Projection(store, prefix+"net.2.weight", (width, inner), tile)
        nodes = verify_archive(out, x, first, last)
        report["input_sha256"] = file_hash(out / "ffn.input.bf16")
        runtime = recorded_metrics(args.target, out, f"H3 DiT FFN S{args.tokens}")
        report["runtime"] = runtime
        report["compute_utilization"] = record_h3_utilization(out, target, runtime, nodes)
        plan = json.loads((out/"graph_plan.json").read_bytes())
        actual_bits = np.fromfile(out/"actual.0.bin", "<u2")
        actual = (actual_bits.astype("<u4") << 16).view("<f4")
        if actual.size != x.numel() or not np.isfinite(actual).all():
            raise ValueError("invalid device FFN output")
        def projection_reference(projection, values, name):
            resident = any(item.get("node") == name and item.get("partial_sum_home") == "mxm_accumulator"
                           for item in plan.get("strategy_selections", []))
            lanes = target["topology"]["lanes_per_tile"] if resident else None
            return projection.reference(values, projection_k_page_width(plan, name), lanes)
        inputs = []
        for i, packed in enumerate(projection_reference(first, [x,x,x], "ffn.w1")):
            up, gate = packed.chunk(2,dim=1)
            if i == 0:
                inputs.append(hardware_swiglu(up, gate))
            elif i == 1:
                inputs.append((F.silu(gate).bfloat16().float() * up).bfloat16().float())
            else:
                inputs.append(F.silu(gate)*up)
        for name, ref in zip(("hardware_order_w8","pytorch_w8","checkpoint_fp32"),
                             projection_reference(last, inputs, "ffn.w2")):
            if not torch.isfinite(ref).all():
                raise ValueError("non-finite reference " + name)
            report[name] = compare(actual, ref.numpy().ravel(), report["rtol"], report["atol"])
            if name == "hardware_order_w8":
                expected_bits = ref.bfloat16().view(torch.uint16).numpy().ravel()
                different = actual_bits != expected_bits
                zeros = ((actual_bits | expected_bits) & 0x7fff) == 0
                report[name]["bf16_bit_mismatches"] = int(np.count_nonzero(different))
                report[name]["signed_zero_mismatches"] = int(np.count_nonzero(different & zeros))
        check = report["hardware_order_w8"]
        if check["outside_tolerance"] or check["relative_l2"] > report["limit_relative_l2"]:
            raise ValueError("FFN exceeds the fixed hardware-order tolerance")
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--input", type=Path, help="BF16 input after residual, norm and modulation")
    cli.add_argument("--tokens", type=int, default=320)
    cli.add_argument("--seed", type=int, default=20261126)
    cli.add_argument("--target", type=Path, default=ROOT.parent/"FTLPU-CMODEL/config/ftlpu-max.json")
    cli.add_argument("--out", type=Path, required=True, help="existing archive to rescore")
    cli.add_argument("--score-existing", action="store_true", required=True,
                     help="verify archived inputs and evaluate the saved device output only")
    args = cli.parse_args()
    if args.tokens < 1:
        cli.error("--tokens must be positive")
    torch.set_num_threads(4)
    with torch.inference_mode():
        rescore(args)
