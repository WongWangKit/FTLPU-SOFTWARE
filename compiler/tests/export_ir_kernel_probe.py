"""Import two pinned PyTorch 2.9 graphs to Kernel IR for feasibility testing."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
import transformers.integrations.moe  # registers grouped_mm_fallback for torch.export.load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ftlpu_frontend.moe import MoeKernel, RoutingPolicy, write_qwen3_next_operands


# Exact graph guards include operator overloads, edges, attributes and literals.
# New model shapes or exporter versions require reviewing their graph first.
GRAPHS = {
    "glm": "3b79c58aa3733673a5167a030387b801e889438e7c3f8bac33029003306032fc",
    "moe": "eb564db0266255e2c2b89c73e8785ccbf1c6ad7811e3c3f3c88fc3c0d78c5495",
}


def lower_moe(ep, source, dest):
    weights = ep.state_dict
    nodes = {node.name: node for node in ep.graph.nodes}
    params = ep.graph_signature.inputs_to_parameters

    def weight(name):
        return weights[params[nodes[name].name]].detach()

    k = nodes["topk_default"].args[1]
    policy = RoutingPolicy(k=k, score_function="softmax", shared_expert="sigmoid")
    for case in range(3):
        x = torch.from_numpy(np.load(source / f"input{case}.npy")).bfloat16()
        args = (x.flatten(0, 1), weight("p_gate_weight"), weight("p_experts_gate_up_proj"),
                weight("p_experts_down_proj"), torch.cat((weight("p_shared_expert_gate_proj_weight"),
                weight("p_shared_expert_up_proj_weight"))), weight("p_shared_expert_down_proj_weight"),
                weight("p_shared_expert_gate_weight"))
        kernel = MoeKernel(policy, tuple(t.contiguous() for t in args))
        if case == 0:
            kernel.write(dest / "model.kernel.mlir")
        write_qwen3_next_operands(kernel, dest / f"operands{case}.bf16")

        # Observe graph values directly so verification covers routing as well as output.
        interpreter = torch.fx.Interpreter(ep.graph_module, garbage_collect_values=False)
        values = [x if s.target is None else weights[s.target] for s in ep.graph_signature.input_specs]
        (result,) = interpreter.run(*values)
        env = interpreter.env
        ids = env[nodes["getitem_1"]]
        logits = env[nodes["linear_3"]]
        hf = np.load(source / f"hf{case}.npy").reshape(result.shape)
        np.testing.assert_array_equal(result.float().numpy(), hf)
        np.savez(dest / f"reference{case}.npz", experts=logits.shape[1], ids=ids.numpy(),
                 logits=logits.gather(1, ids).float().numpy(),
                 weights=env[nodes["to"]].float().numpy(),
                 shared=env[nodes["sigmoid"]].flatten().float().numpy(),
                 output=hf.reshape(-1, hf.shape[-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=GRAPHS)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    ep = torch.export.load(args.source / "capture.pt2")
    digest = hashlib.sha256(str(ep.graph).encode()).hexdigest()
    if digest != GRAPHS[args.model]:
        raise ValueError(f"unrecognized graph for {args.model}: {digest}")
    args.dest.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        if args.model == "moe":
            lower_moe(ep, args.source, args.dest)
        else:
            from export_ir_glm_kernel import lower_glm
            lower_glm(ep, args.source, args.dest)


if __name__ == "__main__":
    main()
