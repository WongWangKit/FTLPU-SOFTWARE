"""BF16 recurrence only, with a real FP32 state edge across two device calls."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from run_fx_device import run_device, verify_state_handoff


class Recurrence(torch.nn.Module):
    def forward(self, query, key, value, decay, beta, state):
        tokens, heads = decay.shape
        k, v = key.shape[1] // heads, value.shape[1] // heads
        q = query.reshape(tokens, heads, k).float()
        key = key.reshape(tokens, heads, k).float()
        value = value.reshape(tokens, heads, v).float()
        carry = state.reshape(heads, k, v)
        ys = []
        for i in range(tokens):
            scaled = carry * decay[i].reshape(heads, 1, 1)
            column = key[i].unsqueeze(-1)
            remembered = (scaled * column).sum(dim=1)
            residual = (value[i] - remembered) * beta[i].unsqueeze(-1)
            carry = scaled + column * residual.unsqueeze(1)
            ys.append((carry * q[i].unsqueeze(-1)).sum(dim=1))
        return torch.stack(ys).reshape(tokens, heads*v).bfloat16(), carry.reshape(heads*k, v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "target", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--verify-ddr", action="store_true", help="also check runtime DMA handoff")
    args = parser.parse_args()
    torch.manual_seed(124)
    model = Recurrence()
    state = reference = torch.randn(64, 32) * .07
    for t in (32, 1):
        out = args.out / f"t{t}"
        qkv = tuple((torch.randn(t, 64) * .12).bfloat16() for _ in range(3))
        inputs = (*qkv, torch.rand(t, 2)*.39+.6, torch.rand(t, 2)*.7+.1)
        expected, reference = model(*inputs, reference)
        y, carry = run_device(model, (*inputs, state), build=args.build, target=args.target,
                              out=out, state={"state": 1})
        output = torch.frombuffer(bytearray(y.read_bytes()), dtype=torch.bfloat16).reshape(t, 64)
        state = torch.frombuffer(bytearray(carry.read_bytes()), dtype=torch.float32).reshape(64, 32)
        errors = [float((a-b).abs().max()) for a, b in ((output, expected), (state, reference))]
        print(t, errors, flush=True)
        torch.testing.assert_close(output, expected, rtol=0, atol=2e-5)
        torch.testing.assert_close(state, reference, rtol=0, atol=1e-6)
        (out / "summary.json").write_text(json.dumps(dict(tokens=t, max_abs=errors)))

    if args.verify_ddr:
        verify_state_handoff(args.out / "t32", args.out / "t1", build=args.build,
                             target=args.target, out=args.out / "ddr")


if __name__ == "__main__":
    main()
