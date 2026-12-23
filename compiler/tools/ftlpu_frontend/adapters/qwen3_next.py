"""Bind the shared and routed projections in Kernel ABI order."""
import torch
from ..moe import RoutingPolicy, routing_attributes


def lower_moe(ep, builder, c, batch, seq, h):
    b = builder.bindings
    k, e = c["k"], c["experts"]
    if not (0 < k <= e and c["last_expert"] == e - 1 and c["assignment_count"] == batch * seq * k):
        raise ValueError("inconsistent top-k, histogram bounds or inverse permutation length")
    if any(role not in b.placeholders for role in (c["expert_down"], c["shared_down"])):
        raise ValueError("expert down projections must consume lifted parameters")
    f = c["expert_down"].meta["val"].shape[-1]
    sf = c["shared_down"].meta["val"].shape[-1]
    shapes = dict(router=(e,h), expert_gate_up=(e,2*f,h), expert_down=(e,h,f),
                  shared_gate=(sf,h), shared_up=(sf,h), shared_down=(h,sf), shared_router=(1,h))
    weights = {key: b.tensor(ep, c[key], "PARAMETER", torch.bfloat16, shape)
               for key, shape in shapes.items()}
    b.record("hidden", [c["input"]], (batch * seq, h), "bf16", "flatten batch and sequence")
    args = [builder.declare("arg0", b.operands[0]["type"])]
    for role, keys in [("router", ["router"]), ("expert_gate_up", ["expert_gate_up"]),
                       ("expert_down", ["expert_down"]), ("shared_gate_up", ["shared_gate","shared_up"]),
                       ("shared_down", ["shared_down"]), ("shared_router", ["shared_router"])]:
        value = torch.cat([weights[key] for key in keys]) if len(keys) > 1 else weights[keys[0]]
        b.record(role, [c[key] for key in keys], value.shape, "bf16",
                 "concatenate axis 0 in source order" if len(keys) > 1 else "identity", value)
        name = f"arg{len(args)}"
        ty = b.operands[-1]["type"]
        args.append(builder.declare(name, ty))
    policy = RoutingPolicy(k=k, score_function="softmax", shared_expert="sigmoid")
    return builder.emit("result", "moe", args, builder.types["arg0"], routing_attributes(policy))
