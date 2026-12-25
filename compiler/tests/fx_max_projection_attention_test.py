"""Short, synthetic MAX regressions through PyTorch, the compiler and the device ABI."""
import argparse
import csv
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "compiler/tools"), str(ROOT / "tools")]
from ftlpu_frontend.block_linear import BlockLinear
from ftlpu_frontend.composites import shared_kv_attention
from run_fx_device import run_device


class SharedKV(torch.nn.Module):
    def __init__(self, heads):
        super().__init__()
        sinks = torch.tensor([-.75, .25, -.5, .5]) if heads == 4 else torch.linspace(-.75, .5, heads)
        self.register_buffer("sinks", sinks)

    def forward(self, q, kv):
        return shared_kv_attention(q, kv, self.sinks, window=128)


def projection(groups, k, n):
    codes = torch.randint(-3, 4, (n*groups, k), dtype=torch.int8).to(torch.float8_e4m3fn)
    scales = torch.randint(-3, 4, (groups*n//32, k//32)).float().exp2().to(torch.float8_e8m0fnu)
    layer = BlockLinear(codes, scales, 32, groups=groups)
    # Binary fractions let us check exact BF16 results. Exercise the first
    # and last elements of every physical panel, including a partial K tail.
    x = torch.zeros(8, groups, k, dtype=torch.bfloat16)
    for g in range(groups):
        x[:, g, ::320] = (g+1)*.5
        x[:, g, 319::320] = -.25
        x[:, g, -1] = .125
        x[torch.arange(8), g, torch.arange(8)*31+1] = 1
    return layer, (x.flatten(1),)


def check_wave(trace):
    with trace.open(encoding="utf8") as f:
        intervals = [(r["resource"], int(r["start"]), int(r["end"])) for r in csv.DictReader(f)
                     if r["resource"].startswith("MXM.") and r["resource"].endswith(".Compute")
                     and "evidence=observed" in r["detail"]]
    starts = {a for _, a, _ in intervals}
    required = {f"MXM.{side}{index}.Compute" for side in "EW" for index in range(2)}
    waves = [t for t in sorted(starts) if {u for u, a, b in intervals if a <= t < b} >= required]
    if len(waves) != 2:
        raise AssertionError("expected simultaneous four-MXM compute in both QK and PV")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "target", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--case", choices=["groups", "n", "k", "flash"], required=True)
    args = parser.parse_args()
    torch.manual_seed(212)
    if args.case == "flash":
        model = SharedKV(4)
        inputs = tuple((torch.randn(1, 32, h, 128)*.05).bfloat16() for h in (4, 1))
    else:
        model, inputs = projection(*{"groups": (2, 320, 640), "n": (1, 4096, 1024),
                                     "k": (1, 8320, 640)}[args.case])
    expected = model(*inputs).contiguous()
    result, = run_device(model, inputs, build=args.build, target=args.target,
                         out=args.out, connected=True)
    y = torch.frombuffer(bytearray(result.read_bytes()), dtype=torch.bfloat16).reshape(expected.shape)
    if args.case == "flash":
        check_wave(args.out / "runtime.pipeline.csv")
        # Match the short attention acceptance criteria in fx_model_blocks_test.
        a, b = y.flatten().double(), expected.flatten().double()
        relative_l2 = (a-b).norm()/b.norm()
        cosine = torch.nn.functional.cosine_similarity(a, b, dim=0)
        if not (relative_l2 < .01 and cosine > .9999):
            raise AssertionError(f"attention mismatch {relative_l2=} {cosine=}")
    else:
        torch.testing.assert_close(y, expected, atol=0, rtol=0)
    print(args.case, "max_abs", (y.float()-expected.float()).abs().max().item())


if __name__ == "__main__":
    main()
