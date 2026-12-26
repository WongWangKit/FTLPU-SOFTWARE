"""Shared PyTorch fixture for projected attention with explicit rounding boundaries."""
import torch
from torch import nn

from ftlpu_frontend.attention import attention_bshd, head_rms_norm, multi_axis_rope


class ProjectedAttention(nn.Module):
    def __init__(self, projections, gains, *, heads, width, epsilon, frequencies, theta):
        super().__init__()
        self.q, self.k, self.v, self.out = projections
        self.register_buffer("q_gain", gains[0])
        self.register_buffer("k_gain", gains[1])
        self.heads, self.width = heads, width
        self.epsilon, self.freq, self.theta = epsilon, frequencies, theta

    def rotary(self, x, positions, gain):
        rows = head_rms_norm(x.reshape(-1, self.width), gain, self.epsilon)
        return multi_axis_rope(rows.reshape(x.shape[0], self.heads, self.width),
                               positions, self.freq, self.theta)

    def forward(self, positions, hidden):
        q = self.rotary(self.q(hidden), positions, self.q_gain)
        k = self.rotary(self.k(hidden), positions, self.k_gain)
        shape = (1, hidden.shape[0], self.heads, self.width)
        v = self.v(hidden).reshape(-1, self.width).reshape(shape)
        context = attention_bshd(q.reshape(shape), k.reshape(shape), v)
        return self.out(context.reshape(hidden.shape[0], -1), output_dtype=torch.float32)
