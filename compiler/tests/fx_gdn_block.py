"""Synthetic BF16 gated delta block for testing the public frontend and state edges."""
import torch
from torch.nn import functional as F

from fx_gated_delta_rule_test import Recurrence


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
