"""Recognize a Hugging Face MoE boundary before expert loops are decomposed."""

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class RoutingPolicy:
    k: int
    score_function: str
    group_reduce: str = "none"
    groups: int = 1
    top_groups: int = 1
    choice_bias: bool = False
    normalize: bool = True
    routed_scale: float = 1.0
    shared_expert: str = "none"


@dataclass(frozen=True)
class MoeKernel:
    policy: RoutingPolicy
    operands: tuple[torch.Tensor, ...]

    def write(self, path: Path):
        def tensor_type(value):
            if value.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"unsupported MoE operand dtype: {value.dtype}")
            dims = "x".join(str(dim) for dim in value.shape)
            return f"tensor<{dims}x{'bf16' if value.dtype == torch.bfloat16 else 'f32'}>"

        types = [tensor_type(value) for value in self.operands]
        arguments = [f"%arg{i}" for i in range(len(types))]
        signature = ", ".join(f"{arg}: {ty}" for arg, ty in zip(arguments, types))
        policy = self.policy
        normalize = str(policy.normalize).lower()
        choice_bias = str(policy.choice_bias).lower()
        attributes = (
            f'k = {policy.k} : i64, score_function = "{policy.score_function}", '
            f'group_reduce = "{policy.group_reduce}", groups = {policy.groups} : i64, '
            f'top_groups = {policy.top_groups} : i64, choice_bias = {choice_bias}, '
            f'normalize = {normalize}, routed_scale = {policy.routed_scale:.8e} : f32, '
            f'shared_expert = "{policy.shared_expert}"'
        )
        path.write_text(
            "module {\n"
            f"  func.func @moe({signature}) -> {types[0]} {{\n"
            f'    %result = "ftlpu.kernel.moe"({", ".join(arguments)}) '
            f'{{{attributes}}} : ({", ".join(types)}) -> {types[0]}\n'
            f"    return %result : {types[0]}\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        )


def recognize_moe(module, hidden: torch.Tensor) -> MoeKernel:
    """Match an unmodified HF module and collect the tensors in Kernel ABI order."""
    from transformers.activations import ACT2FN
    from transformers.models.qwen3_next.modeling_qwen3_next import (
        Qwen3NextExperts,
        Qwen3NextMLP,
        Qwen3NextSparseMoeBlock,
        Qwen3NextTopKRouter,
    )

    if type(module) is not Qwen3NextSparseMoeBlock:
        raise ValueError(f"unsupported HF MoE boundary: {type(module).__qualname__}")
    if module.training or hidden.ndim != 3 or not hidden.is_contiguous():
        raise ValueError("MoE export requires eval mode and contiguous [B,S,H] hidden states")
    silu = type(ACT2FN["silu"])
    if (type(module.gate) is not Qwen3NextTopKRouter
            or type(module.experts) is not Qwen3NextExperts
            or type(module.shared_expert) is not Qwen3NextMLP
            or type(module.shared_expert_gate) is not torch.nn.Linear
            or module.shared_expert_gate.bias is not None
            or type(module.experts.act_fn) is not silu
            or type(module.shared_expert.act_fn) is not silu):
        raise ValueError("unsupported Qwen3-Next router, expert or shared branch")
    gate = module.gate
    shared = module.shared_expert
    policy = RoutingPolicy(k=gate.top_k, score_function="softmax",
                           normalize=gate.norm_topk_prob, shared_expert="sigmoid")
    operands = (
        hidden.flatten(0, 1), gate.weight, module.experts.gate_up_proj,
        module.experts.down_proj, torch.cat((shared.gate_proj.weight, shared.up_proj.weight)),
        shared.down_proj.weight, module.shared_expert_gate.weight,
    )
    return MoeKernel(policy, tuple(value.detach().contiguous() for value in operands))


def write_qwen3_next_operands(kernel: MoeKernel, path: Path):
    """Write little-endian BF16 tensors in the same order as Kernel arguments."""
    if any(value.device.type != "cpu" or value.dtype != torch.bfloat16
           for value in kernel.operands):
        raise ValueError("Qwen3-Next tile operands must be CPU BF16 tensors")
    with path.open("wb") as stream:
        for value in kernel.operands:
            stream.write(value.view(torch.int16).numpy().astype("<i2", copy=False).tobytes())
