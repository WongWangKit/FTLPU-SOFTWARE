"""Run the official H3 FL2VA DiT FFN from its modulated BF16 input boundary."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "compiler/tools"), str(ROOT / "tools")]
from import_hf_decoder_layer import SafeTensorFile
from native_vector_reference import native_silu
from wan_qkv_numeric_report import compare, ordered_projection, projection_k_page_width
from ftlpu_frontend.quantized import BlockLinear, dequantized_nk, quantize_blocks
from model_evidence import runtime_metrics
from run_model_tests import digest as file_hash
from run_fx_device import run_device
from lpu32_trace_utilization import measure_model_compute


class PackedFFN(torch.nn.Module):
    def __init__(self, up_gate, down):
        super().__init__()
        self.up_gate = up_gate
        self.down = down

    def forward(self, x):
        up, gate = self.up_gate(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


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
            codes, scales = quantize_blocks(weight, self.tile)
            yield start, weight, codes, scales

    def module(self):
        n, k = self.bits.shape
        codes = np.empty((k, n), dtype=np.int8)
        scales = []
        for start, _, stripe, scale in self.stripes():
            codes[:, start:start+stripe.shape[1]] = stripe
            scales.append(scale)
        return BlockLinear(torch.from_numpy(codes.T), torch.from_numpy(np.concatenate(scales)), self.tile)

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
                  compiler_entry="torch.export / connected Kernel / ModelSession", rtol=.008, atol=.00002, limit_relative_l2=.001)
    def save():
        destination = out/"summary.json"
        path = destination.with_suffix(".tmp")
        path.write_text(json.dumps(report, indent=2))
        path.replace(destination)
    save()
    try:
        store = SafeTensorFile(checkpoint)
        prefix = "transformer_blocks.0.ff."
        first = Projection(store, prefix+"net.0.proj.weight", (2*inner, width), tile)
        last = Projection(store, prefix+"net.2.weight", (width, inner), tile)
        model = PackedFFN(first.module(), last.module())
        stage = out / "device"
        outputs = run_device(model, (x.bfloat16(),), build=args.build, target=args.target,
                             out=stage, connected=True)
        user, = (row for row in json.loads((stage/"bindings.json").read_bytes())["operands"]
                 if row["kind"] == "USER_INPUT")
        logical = (stage/"logical_inputs.txt").read_text(encoding="utf8").splitlines()
        captured = Path(logical[user["index"]])
        if captured.read_bytes() != x.bfloat16().view(torch.uint8).numpy().tobytes():
            raise ValueError("captured FFN input does not match the reference")
        report["input_sha256"] = file_hash(captured)
        formats = set()
        for manifest in (stage/"runtime_icu_programs").rglob("native_images.csv"):
            with manifest.open(encoding="utf-8-sig", newline="") as stream:
                formats.update(row["format"] for row in csv.DictReader(stream) if int(row["words"]) > 0)
        if not {"NMX2", "NVX1"} <= formats:
            raise ValueError("missing native FFN execution images")
        report["plan"] = dict(file=str(stage/"plan.mlir"), sha256=file_hash(stage/"plan.mlir"))
        report["runtime"] = runtime_metrics(stage)
        report["compute_utilization"] = measure_model_compute(
            stage, report["runtime"]["output_ready_cycle"], target["throughput"]["mxms_per_hemisphere"],
            tile * tile, {"up_gate": args.tokens*width*2*inner, "down": args.tokens*inner*width},
            vxm_slots=target["vxm"]["alus"])
        plan = json.loads((stage/"graph_plan.json").read_bytes())
        projections = list(dict.fromkeys(n["name"].split(".")[0] for n in plan["nodes"]
                                         if ".page" in n["name"]))
        if len(projections) != 2:
            raise ValueError("expected two projection page families for reduction-order validation")
        actual_bits = np.fromfile(outputs[0], "<u2")
        actual = (actual_bits.astype("<u4") << 16).view("<f4")
        if actual.size != x.numel() or not np.isfinite(actual).all():
            raise ValueError("invalid device FFN output")
        def projection_reference(projection, values, name):
            lanes = target["topology"]["lanes_per_tile"]
            return projection.reference(values, projection_k_page_width(plan, name), lanes)
        inputs = []
        for i, packed in enumerate(projection_reference(first, [x,x,x], projections[0])):
            up, gate = packed.chunk(2,dim=1)
            if i == 0:
                silu = torch.from_numpy(native_silu(gate.numpy())).bfloat16().float()
                inputs.append((silu * up).bfloat16().float())
            elif i == 1:
                inputs.append((F.silu(gate).bfloat16().float() * up).bfloat16().float())
            else:
                inputs.append(F.silu(gate)*up)
        for name, ref in zip(("hardware_order_w8","pytorch_w8","checkpoint_fp32"),
                             projection_reference(last, inputs, projections[1])):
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
    args = cli.parse_args()
    if args.tokens < 1:
        cli.error("--tokens must be positive")
    torch.set_num_threads(4)
    with torch.inference_mode():
        run(args)
