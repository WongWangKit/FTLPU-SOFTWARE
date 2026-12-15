"""Run the official H3 FL2VA DiT FFN from its modulated BF16 input boundary."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from minimax_h3_attention_input_test import export_projection_plan, file_hash, record_h3_utilization, verify_connected_replay
from minimax_h3_packed_swiglu import hardware_swiglu, packed_swiglu
from wan_pre_ffn_test import Graph, ROOT, SafeTensorFile, bf16_bits, compare, execute_graph, ordered_projection
from native_mxm_reference import ordered_native_gemm
from wan_qkv_numeric_report import projection_k_page_width
from wan_qkv_runtime_test import recorded_metrics
from wan_weight_quantization import dequantized_nk, quantize, scale_attributes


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

    def append(self, graph, name, x):
        n, k = self.bits.shape
        codes = np.empty((k, n), dtype=np.int8)
        scales = []
        for start, _, stripe, scale in self.stripes():
            codes[:, start:start+stripe.shape[1]] = stripe
            scales.append(scale)
        rhs = graph.constant(name + ".weight", codes, "i8")
        rows = x["shape"][0]
        attrs = f'm={rows}:i64,k={k}:i64,n={n}:i64,unit="MXM",' + scale_attributes(np.concatenate(scales))
        acc = graph.op(name, "matmul", [x, rhs], attrs, [rows, n], "f32")
        return graph.op(name + ".bf16", "vector_alu", [acc, acc],
                        'kind="cast",use_immediate=true,immediate=0.0:f32,reduce=false', [rows, n], "bf16")

    def reference(self, inputs, page, native_lanes=None):
        hw, w8, fp = inputs
        result = [[] for _ in inputs]
        for _, weight, codes, scales in self.stripes():
            w = dequantized_nk(codes, scales, self.tile)
            matrix = w.T.contiguous().numpy()
            acc = (ordered_native_gemm(hw.numpy(), matrix, self.tile, native_lanes) if native_lanes
                   else ordered_projection(hw.numpy(), matrix, self.tile, page))
            result[0].append(torch.from_numpy(acc).bfloat16().float())
            result[1].append(F.linear(w8, w).bfloat16().float())
            result[2].append(F.linear(fp, torch.from_numpy(weight)))
        return [torch.cat(parts, dim=1) for parts in result]


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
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
                  compiler_entry="connected Kernel and saved Plan", rtol=.008, atol=.00002, limit_relative_l2=.001)
    def save():
        destination = out/("rescore.json" if args.score_existing else "summary.json")
        path = destination.with_suffix(".tmp")
        path.write_text(json.dumps(report, indent=2))
        path.replace(destination)
    save()
    try:
        store = SafeTensorFile(checkpoint)
        prefix = "transformer_blocks.0.ff."
        first = Projection(store, prefix+"net.0.proj.weight", (2*inner, width), tile)
        last = Projection(store, prefix+"net.2.weight", (width, inner), tile)
        graph = Graph(out, verify_existing=args.score_existing)
        boundary = graph.constant("ffn.input", bf16_bits(x.numpy()), "bf16")
        report["input_sha256"] = file_hash(out/"ffn.input.bf16")
        packed = first.append(graph, "ffn.w1", boundary)
        y = last.append(graph, "ffn.w2", packed_swiglu(graph, packed))
        graph.save([y])
        plan_path = args.input_plan or out/"plan.mlir"
        if args.score_existing:
            report["compiler_entry"] = "rescored recorded device execution"
        elif args.graph_entry:
            report["compiler_entry"] = "logical graph to Schedule"
        elif args.input_plan:
            report["plan"] = dict(file=str(plan_path.resolve()), sha256=file_hash(plan_path))
        else:
            report["plan"] = export_projection_plan(args.build, args.target, out, 1, True, select_feasible=True)
        save()
        title = f"H3 DiT FFN S{args.tokens}"
        if args.score_existing:
            runtime = recorded_metrics(args.target, out, title)
        else:
            runtime = execute_graph(args.build, args.target, out, title, progress=True,
                                    connected=not args.graph_entry,
                                    input_plan=None if args.graph_entry else plan_path)
            verify_connected_replay(out, report.get("plan"))
        report["runtime"] = runtime
        report["compute_utilization"] = record_h3_utilization(out, target, runtime, graph.nodes)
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
    cli.add_argument("--build", type=Path, default=ROOT/"build-max")
    cli.add_argument("--out", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--input-plan", type=Path, help="replay a previously selected public Plan for this graph")
    mode.add_argument("--graph-entry", action="store_true", help="compare the existing graph-to-Schedule entry")
    mode.add_argument("--score-existing", action="store_true",
                      help="verify the saved graph and every input before rescoring an actual device run")
    args = cli.parse_args()
    if args.tokens < 1:
        cli.error("--tokens must be positive")
    torch.set_num_threads(4)
    with torch.inference_mode():
        run(args)
