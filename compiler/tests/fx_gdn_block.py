"""Synthetic BF16 gated delta block for testing the public frontend and state edges."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from fx_gated_delta_rule_test import Recurrence
from run_fx_device import run_device, verify_state_handoff


class GatedDeltaBlock(Recurrence):
    """One sequence, two value heads per query/key head, four causal taps."""
    def __init__(self, hidden, heads, dim):
        super().__init__()
        self.dim = dim
        self.heads = heads
        width = heads * dim
        self.qkv = torch.nn.Linear(hidden, 4*width, bias=False, dtype=torch.bfloat16)
        self.z = torch.nn.Linear(hidden, 2*width, bias=False, dtype=torch.bfloat16)
        self.output = torch.nn.Linear(2*width, hidden, bias=False, dtype=torch.bfloat16)
        self.register_buffer("conv", (.1*torch.randn(4*width, 1, 4)).bfloat16())
        self.register_buffer("gain", torch.ones(dim, dtype=torch.bfloat16))
        for name in ("a", "b"):
            self.register_buffer(name, (torch.randn(hidden, 2*heads)*hidden**-.5).bfloat16())
        self.register_buffer("bias", torch.randn(2*heads)*.01)
        self.register_buffer("rate", -torch.rand(1, 2*heads).exp())

    def forward(self, x, history, state):
        tokens, h, d = x.shape[0], self.heads, self.dim
        width = h*d
        rows = torch.cat((history, self.qkv(x)), 0)
        filtered = F.conv1d(rows.T.unsqueeze(0), self.conv, groups=4*width)
        channels = F.silu(filtered.reshape(4*width, tokens).T).T

        def expand(matrix, scale):
            wide = matrix.T.reshape(tokens*h, d).float()
            inv = torch.rsqrt((wide*wide).sum(-1, keepdim=True)+1e-6)
            normalized = (wide*(inv*scale)).bfloat16().reshape(tokens, h, d)
            return normalized.repeat_interleave(2, dim=1).reshape(tokens, 2*width)

        q = expand(channels[:width], d**-.5)
        k = expand(channels[width:2*width], 1.)
        v = channels[2*width:].T
        logits = x.float() @ self.a.float()
        decay = torch.exp(F.softplus(logits + self.bias)*self.rate.expand(tokens, 2*h))
        beta = torch.sigmoid(x.float() @ self.b.float())
        y, carry = super().forward(q, k, v, decay, beta, state)
        gate = self.z(x).reshape(tokens*2*h, d)
        norm = F.rms_norm(y.reshape(tokens*2*h, d), (d,), self.gain, 1e-6)
        return self.output((norm*F.silu(gate)).reshape(tokens, 2*width)), carry, rows[-3:]


def sample(tokens, hidden=2048, heads=16, dim=128):
    model = GatedDeltaBlock(hidden, heads, dim).eval()
    inputs = ((.1*torch.randn(tokens, hidden)).bfloat16(),
              (.1*torch.randn(3, 4*heads*dim)).bfloat16(),
              .01*torch.randn(2*heads*dim, dim))
    return model, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "target", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--decode-steps", type=int, default=2)
    parser.add_argument("--verify-ddr", action="store_true", help="also replay all packages in one ModelSession")
    parser.add_argument("--small", action="store_true", help="use H64, QK1/V2, D32")
    args = parser.parse_args()
    if args.tokens < 1 or args.decode_steps < int(args.verify_ddr):
        parser.error("invalid sequence length")
    torch.manual_seed(123)
    model, (x, history, state) = sample(args.tokens, *((64, 1, 32) if args.small else (2048, 16, 128)))
    # Keep the reference state independent, including after a successful
    # approximate comparison. Only the device state feeds the next call.
    ref_history, ref_state = history, state
    stages = []
    for step in range(args.decode_steps + 1):
        folder = args.out / ("prefill" if not step else f"decode{step}")
        if step:
            x = (.1*torch.randn(1, x.shape[1])).bfloat16()
        with torch.no_grad():
            y, ref_state, ref_history = model(x, ref_history, ref_state)
        paths = run_device(model, (x, history, state), build=args.build, target=args.target,
                           out=folder, state={"state": 1, "history": 2}, device_tasks=True)
        stages.append(folder)
        refs = (y, ref_state, ref_history)
        actual = tuple(torch.frombuffer(bytearray(path.read_bytes()), dtype=ref.dtype).reshape(ref.shape)
                       for path, ref in zip(paths, refs, strict=True))
        errors = [float((a.float()-r.float()).abs().max()) for a, r in zip(actual, refs)]
        print(folder, errors, flush=True)
        for a, r, limit in zip(actual, refs, (2e-5, 1e-6, 0)):
            torch.testing.assert_close(a, r, rtol=0, atol=limit)
        _, state, history = actual
        (folder/"summary.json").write_text(json.dumps(dict(tokens=len(x), max_abs=errors,
            states=["state", "history"], transport="public ABI outputs"), indent=2))
    if args.verify_ddr:
        verify_state_handoff(*stages, build=args.build, target=args.target, out=args.out/"ddr")


if __name__ == "__main__":
    main()
