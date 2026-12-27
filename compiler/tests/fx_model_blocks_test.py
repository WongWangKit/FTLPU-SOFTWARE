"""Seeded connected PyTorch checks at short model boundaries, with device-only execution."""
import argparse
import csv
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"compiler/tools"), str(ROOT/"tools")]
from ftlpu_frontend.composites import residual_collapse, residual_expand, shared_kv_attention
from block_weight_quantization import dequantized_nk
from ftlpu_frontend.block_linear import BlockLinear
from native_vector_reference import native_silu
from native_mxm_reference import ordered_native_gemm
from deepseek_v41_pre_moe_module import PreMoE, synthetic_parameters
from device_target import sxm_architecture
from fx_gated_delta_rule_test import Recurrence, Stateful
from frontend_h3_ffn_test import FeedForward
from run_fx_device import run_device


class SharedAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("sinks", torch.tensor([-.75, .25]))

    def forward(self, q, kv):
        return shared_kv_attention(q, kv, self.sinks, window=128)


class ProducedGates(Recurrence):
    def forward(self, query, key, value, decay, beta, state):
        return super().forward(query, key, value, decay*.5, beta*.75, state)


class Residual(torch.nn.Module):
    def forward(self, x, pre, post, comb):
        y = residual_collapse(x, pre)
        return y, residual_expand(y, x, post, comb)


def tensors(case, word, decode_batch=32):
    def bf(*shape):
        return (torch.randn(*shape)*.1).bfloat16()

    if case == "decode":
        model = PreMoE(synthetic_parameters(), 1e-5, position=3, groups=2, iterations=2)
        b = decode_batch
        return model, (bf(b, 4, 64), bf(b, 4), bf(4*b, 128)), {"cache": 18}
    if case == "pre_moe":
        model = PreMoE(synthetic_parameters(), 1e-5, groups=2, iterations=2)
        return model, (bf(32, 4, 64), bf(32, 4)), None
    if case == "dual_state":
        t = 1
        inputs = (bf(t, 32), bf(3, 32), bf(t, 64), torch.rand(t, 2),
                  torch.rand(t, 2), torch.randn(64, 32)*.1)
        return Stateful(), inputs, {"state": 1, "history": 2}
    if case == "gdn":
        x = (*(bf(1, 64) for _ in range(3)), torch.rand(1, 2), torch.rand(1, 2),
             torch.randn(64, 32)*.1)
        return ProducedGates(), x, {"state": 1}
    if case == "residual":
        return Residual(), (bf(4, 4, word), bf(4, 4), bf(4, 4), bf(4, 4, 4)), None
    if case == "attention":
        return SharedAttention(), (bf(1, 32, 2, 128), bf(1, 32, 1, 128)), None
    if case == "aligned_fp8":
        # Each row probes one K lane. Exercise all ten scale switches,
        # the order within each parameter vector and both hemispheres.
        codes = bf(640, 320).to(torch.float8_e4m3fn)
        grid = torch.randint(-3, 4, (20, 10)).float().exp2()
        inputs = torch.zeros(32, 320, dtype=torch.bfloat16)
        rows = torch.arange(32)
        inputs[rows, (rows % 10) * 32 + rows] = 1
        return BlockLinear(codes, grid.to(torch.float8_e8m0fnu), 32), (inputs,), None
    if case == "fp8":
        codes = bf(64, 64).to(torch.float8_e4m3fn)
        scales = torch.tensor([[1., .5], [.25, 2.]]).to(torch.float8_e8m0fnu)
        return BlockLinear(codes, scales, 32), (bf(8, 64),), None
    if case == "w8_tail":
        return BlockLinear.from_weight(bf(word-1, word+1), word), (bf(8, word+1),), None
    if case == "w8":
        return BlockLinear.from_weight(bf(word, word), word), (bf(8, word),), None
    if case == "grid":
        return BlockLinear.from_weight(bf(4*word, 2*word), 2*word), (bf(8, 2*word),), None
    first = BlockLinear.from_weight(bf(2*word, word)*.3, word)
    down = BlockLinear.from_weight(bf(word, word)*.3, word)
    return FeedForward(first, down), (bf(8, word),), None


def check_native_ffn(model, x, output_file, word, lanes):
    # These two short projections each fit a single K page. Reconstruct the
    # reduction and BF16 casts independently of the PyTorch eager reference.
    def linear(value, layer):
        weight = dequantized_nk(layer.codes.numpy().T, layer.scales, layer.block)
        dot = ordered_native_gemm(value.float().numpy(), weight.T.contiguous().numpy(), word, lanes)
        return torch.from_numpy(dot).bfloat16()

    up, gate = linear(x, model.up_gate).float().chunk(2, dim=-1)
    active = torch.from_numpy(native_silu(gate.numpy())).bfloat16()
    expected = linear((active.float() * up).bfloat16(), model.down)
    actual = torch.frombuffer(bytearray(output_file.read_bytes()), dtype=torch.bfloat16).reshape_as(expected)
    mismatches = (actual.view(torch.int16) != expected.view(torch.int16)).count_nonzero().item()
    if mismatches:
        raise ValueError(f"{mismatches} FFN outputs differ from the native arithmetic reference")
    return mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "target", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--decode-batch", type=int, default=32)
    parser.add_argument("--case", action="append", required=True,
                        choices=("dual_state", "attention", "aligned_fp8", "gdn", "residual", "fp8", "w8", "w8_tail", "grid", "ffn", "pre_moe", "decode"))
    args = parser.parse_args()
    if args.decode_batch < 1:
        parser.error("--decode-batch must be positive")
    arch = sxm_architecture(args.target)
    config = json.loads(args.target.read_text(encoding="utf-8-sig"))
    word = config["topology"]["tiles_per_slice"] * config["topology"]["lanes_per_tile"]
    failures = {}
    for case in args.case:
        torch.manual_seed(88)
        out = args.out/case
        try:
            model, inputs, state = tensors(case, word, args.decode_batch)
            reference = model(*inputs)
            expected = reference if isinstance(reference, tuple) else (reference,)
            files = run_device(model, inputs, build=args.build, target=args.target, out=out,
                               state=state, connected=True, expected_sxm=arch)
            errors = []
            for file, ref in zip(files, expected, strict=True):
                actual = torch.frombuffer(bytearray(file.read_bytes()), dtype=ref.dtype).reshape(ref.shape)
                if not torch.isfinite(actual).all() or not torch.isfinite(ref).all():
                    raise ValueError("nonfinite tensor")
                diff = (actual.float()-ref.float()).abs()
                errors.append(dict(max_abs=diff.max().item(), nonzero=diff.count_nonzero().item()))
                if case in ("pre_moe", "decode", "attention"):
                    # Reuse the declared pre-MoE tolerances for approximate
                    # reductions and LUTs. Check every diagnostic exit too.
                    a, b = actual.float().flatten().double(), ref.float().flatten().double()
                    errors[-1].update(relative_l2=((a-b).norm()/b.norm()).item(),
                                      cosine=torch.nn.functional.cosine_similarity(a, b, dim=0).item())
                else:
                    torch.testing.assert_close(actual, ref, rtol=0, atol=1e-6 if ref.dtype == torch.float32 else 0)
            if case in ("pre_moe", "decode", "attention"):
                if case == "decode":
                    cache = torch.frombuffer(bytearray(files[18].read_bytes()), dtype=torch.bfloat16).reshape_as(inputs[-1])
                    new_kv = torch.frombuffer(bytearray(files[5].read_bytes()), dtype=torch.bfloat16).reshape_as(expected[5])
                    last = len(cache) - len(new_kv)
                    if not torch.equal(cache[:last], inputs[-1][:last]) or not torch.equal(cache[last:], new_kv):
                        raise ValueError("Decode KV rows must preserve history and use the device KV update")
                (out/"comparison.json").write_text(json.dumps(errors, indent=2))
                if any(not (e["relative_l2"] < .01 and e["cosine"] > .9999) for e in errors):
                    raise ValueError("attention, pre-MoE output or state differs from the PyTorch reference")
            if case == "attention" and word > 32 and config["throughput"]["mxms_per_hemisphere"] > 1:
                with (out/"runtime.pipeline.csv").open(encoding="utf8") as trace:
                    units = {row["resource"] for row in csv.DictReader(trace)
                             if row["resource"].startswith("MXM.") and row["resource"].endswith(".Compute")
                             and "evidence=observed" in row["detail"]}
                if len(units) < 2:
                    raise ValueError("expected observed multi-MXM attention execution")
                errors[0]["active_mxms"] = sorted(units)
            if case == "ffn":
                errors[0]["native_bit_mismatches"] = check_native_ffn(
                    model, inputs[0], files[0], word, config["topology"]["lanes_per_tile"])
            (out/"summary.json").write_text(json.dumps(dict(
                case=case, status="passed", sxm_architecture=arch, errors=errors), indent=2))
            print(case, errors, flush=True)
        except Exception as exc:
            failures[case] = str(exc)
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    main()
