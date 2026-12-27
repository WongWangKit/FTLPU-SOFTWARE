"""BF16 recurrence with optional convolution history and FP32 state across device calls."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from run_fx_device import run_device, verify_state_handoff
from device_target import sxm_architecture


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


class Stateful(Recurrence):
    def __init__(self, dim=32):
        super().__init__()
        self.dim = dim
        self.register_buffer("weight", torch.randn(dim, 1, 4).bfloat16())

    def forward(self, x, history, v, decay, beta, state):
        tokens = x.shape[0]
        rows = torch.cat((history, x), 0)
        filtered = torch.nn.functional.conv1d(
            rows.T.unsqueeze(0), self.weight, groups=self.dim)
        head = filtered.reshape(self.dim, tokens).T.reshape(tokens, 1, self.dim)
        shared = head.repeat_interleave(2, dim=1).reshape(tokens, 2*self.dim)
        y, carry = super().forward(shared, shared, v, decay, beta, state)
        return y, carry, rows[-3:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "target", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--with-history", action="store_true", help="include a causal filter and a second state edge")
    parser.add_argument("--verify-ddr", action="store_true", help="also check runtime DMA handoff")
    parser.add_argument("--prefill-tokens", type=int, default=32)
    parser.add_argument("--decode-steps", type=int, default=1)
    parser.add_argument("--dim", type=int, choices=(32, 64, 128), default=32)
    parser.add_argument("--seed", type=int, default=124)
    args = parser.parse_args()
    if args.prefill_tokens < 2 or args.decode_steps < 1:
        parser.error("need at least two prefill tokens and one decode step")
    arch = sxm_architecture(args.target)
    torch.manual_seed(args.seed)
    dim = args.dim
    model = Stateful(dim) if args.with_history else Recurrence()
    state = reference = torch.randn(2*dim, dim) * .07
    edges = {"state": 1}
    if args.with_history:
        history = reference_history = (torch.randn(3, dim)*.08).bfloat16()
        edges["history"] = 2
    first = args.out / f"t{args.prefill_tokens}"
    previous = None
    for step in range(args.decode_steps + 1):
        t = 1 if step else args.prefill_tokens
        out = first if not step else args.out / ("t1" if step == 1 else f"decode{step}")
        qkv = tuple((torch.randn(t, 2*dim) * .12).bfloat16() for _ in range(3))
        inputs = (*qkv, torch.rand(t, 2)*.39+.6, torch.rand(t, 2)*.7+.1)
        if args.with_history:
            x = qkv[0][:, :dim].contiguous()
            inputs = (x, history, *inputs[2:])
            expected, reference, reference_history = model(x, reference_history, *inputs[2:], reference)
        else:
            expected, reference = model(*inputs, reference)
        y, carry, *extra = run_device(model, (*inputs, state), build=args.build, target=args.target,
                                      out=out, state=edges, connected=args.with_history, expected_sxm=arch)
        if args.with_history:
            history = torch.frombuffer(bytearray(extra[0].read_bytes()), dtype=torch.bfloat16).reshape(3, dim)
            torch.testing.assert_close(history, reference_history, rtol=0, atol=0)
        output = torch.frombuffer(bytearray(y.read_bytes()), dtype=torch.bfloat16).reshape(t, 2*dim)
        state = torch.frombuffer(bytearray(carry.read_bytes()), dtype=torch.float32).reshape(2*dim, dim)
        errors = [float((a-b).abs().max()) for a, b in ((output, expected), (state, reference))]
        print(t, errors, flush=True)
        torch.testing.assert_close(output, expected, rtol=0, atol=2e-5)
        torch.testing.assert_close(state, reference, rtol=0, atol=1e-6)
        summary = dict(tokens=t, dim=dim, seed=args.seed, sxm_architecture=arch,
                       max_abs=errors, states=sorted(edges),
                       output_mismatches=int((output != expected).sum()),
                       state_mismatches=int((state != reference).sum()))
        if args.with_history:
            summary["history_mismatches"] = int((history != reference_history).sum())
        (out / "summary.json").write_text(json.dumps(summary))

        if args.verify_ddr and previous is not None:
            verify_state_handoff(previous, out, build=args.build, target=args.target,
                                 out=args.out / ("ddr" if step == 1 else f"ddr{step}"),
                                 expected_sxm=arch)
        previous = out


if __name__ == "__main__":
    main()
