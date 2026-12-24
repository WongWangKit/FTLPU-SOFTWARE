"""Shared routing policy for the Kernel MoE ABI."""

from dataclasses import dataclass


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


def routing_attributes(policy):
    normalize = str(policy.normalize).lower()
    choice_bias = str(policy.choice_bias).lower()
    return (
        f'k = {policy.k} : i64, score_function = "{policy.score_function}", '
        f'group_reduce = "{policy.group_reduce}", groups = {policy.groups} : i64, '
        f'top_groups = {policy.top_groups} : i64, choice_bias = {choice_bias}, '
        f'normalize = {normalize}, routed_scale = {policy.routed_scale:.8e} : f32, '
        f'shared_expert = "{policy.shared_expert}"'
    )
