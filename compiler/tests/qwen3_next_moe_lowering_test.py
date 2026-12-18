"""Reference checks for a Qwen3-Next MoE boundary compiled with ftlpu-compile."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def prepare(config, weights, hidden_file, output):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from export_hf_moe import load_hidden, load_moe_layer
    from ftlpu_frontend.moe import recognize_moe, write_qwen3_next_operands

    module = load_moe_layer(config, weights)
    hidden = load_hidden(hidden_file, module.gate.hidden_dim)
    kernel = recognize_moe(module, hidden)
    output.mkdir(parents=True, exist_ok=True)
    kernel.write(output / "moe.kernel.mlir")
    write_qwen3_next_operands(kernel, output / "operands.bf16")

    with torch.inference_mode():
        flat = hidden.flatten(0, 1)
        logits, route_weights, ids = module.gate(flat)
        shared = module.shared_expert_gate(flat).sigmoid().flatten()
        expected = module(hidden).reshape_as(flat).float().numpy()
    # PyTorch does not specify the order of tied Top-K indices. Exercise the
    # exact HF slot order on test inputs with distinct selected scores and a
    # strict margin at the selection boundary.
    ordered = logits.float().sort(descending=True).values
    k = ids.shape[1]
    compared = ordered[:, :k + 1]
    if torch.any(compared[:, 1:] == compared[:, :-1]):
        raise AssertionError("validation inputs tie at or within the selected ranks")
    np.savez(output / "reference.npz", ids=ids.numpy(),
             logits=logits.gather(1, ids).float().numpy(),
             weights=route_weights.float().numpy(), shared=shared.float().numpy(),
             experts=logits.shape[1], output=expected)


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def compare(reference, observed, *, task_rows=2):
    reference = np.load(reference)
    ids = reference["ids"]
    tokens, k = ids.shape
    experts = int(reference["experts"])
    selected = rows(observed / "selected.csv")
    expected_positions = [(t, s) for t in range(tokens) for s in range(k)]
    assert [(int(r["token"]), int(r["slot"])) for r in selected] == expected_positions
    np.testing.assert_array_equal([int(r["expert"]) for r in selected], ids.ravel())
    np.testing.assert_allclose([float(r["logit"]) for r in selected],
                               reference["logits"].ravel(), rtol=2e-6, atol=0)

    expected_assignments = [[] for _ in range(experts + 1)]
    for token in range(tokens):
        for slot in range(k):
            expected_assignments[ids[token, slot]].append(
                (token, slot, reference["weights"][token, slot]))
        expected_assignments[experts].append((token, k, reference["shared"][token]))
    counts = np.array([len(assignment) for assignment in expected_assignments])
    offsets = np.r_[0, counts.cumsum()]
    groups = rows(observed / "groups.csv")
    assert [int(r["expert"]) for r in groups] == list(range(experts + 1))
    np.testing.assert_array_equal([int(r["count"]) for r in groups], counts)
    np.testing.assert_array_equal([int(r["offset"]) for r in groups], offsets[:-1])

    assignments = rows(observed / "assignments.csv")
    expected_records = [(expert, token, slot, weight)
                        for expert, group in enumerate(expected_assignments)
                        for token, slot, weight in group]
    assert [(int(r["expert"]), int(r["token"]), int(r["slot"])) for r in assignments] == [
        (expert, token, slot) for expert, token, slot, _ in expected_records]
    weights = np.array([float(r["weight"]) for r in assignments])
    expected_weights = np.array([record[3] for record in expected_records])
    np.testing.assert_allclose(weights, expected_weights, rtol=0.008, atol=0)

    cycles = json.loads((observed / "cycles.json").read_text(encoding="utf-8"))
    sizes = cycles.get("group_tokens", [tokens])
    pages = cycles.get("group_pages", [cycles.get("weight_pages", 1)])
    assert sum(sizes) == tokens and min(sizes) > 0
    assert len(sizes) == len(pages) == cycles.get("expert_groups", 1)
    active = []
    start = 0
    for size in sizes:
        active.extend(dict.fromkeys(int(e) for row in ids[start:start + size] for e in (*row, experts)))
        start += size
    covered = []
    task_experts = []
    for task in rows(observed / "tasks.csv"):
        expert, begin, size = (int(task[key]) for key in ("expert", "assignment_base", "valid_rows"))
        assert 0 < size <= task_rows and offsets[expert] <= begin < begin + size <= offsets[expert + 1]
        if not task_experts or task_experts[-1] != expert:
            task_experts.append(expert)
        covered.extend(range(begin, begin + size))
    assert task_experts == active
    assert sorted(covered) == list(range(len(expected_records)))

    data = np.fromfile(observed / "output.bf16", dtype="<u2")
    actual = (data.astype(np.uint32) << 16).view(np.float32).reshape(reference["output"].shape)
    expected = reference["output"]
    error = np.abs(actual - expected)
    peak = float(np.max(np.abs(expected)))
    relative_l2 = float(np.linalg.norm(error) / np.linalg.norm(expected))
    assert peak > 0 and relative_l2 < 0.025, relative_l2
    assert error.max() < 0.03 * peak, error.max()
    assert cycles["program_start"] > 0
    panels = expected.shape[-1] // 32
    assert cycles["gathered_vectors"] == 2 * panels * (k + 1) * sum(n * p for n, p in zip(sizes, pages))
    assert cycles["combine_contributions"] == panels * len(expected_records)
    report = dict(tokens=tokens, experts=experts, k=k, ids_matched=tokens * k,
                  expert_counts=counts.tolist(), active_experts=active, assignment_count=len(expected_records),
                  routed_weight_max_abs=float(np.max(np.abs(weights[:-tokens] -
                                                           expected_weights[:-tokens]))),
                  shared_gate_max_abs=float(np.max(np.abs(weights[-tokens:] -
                                                          expected_weights[-tokens:]))),
                  output_max_abs=float(error.max()), output_peak=peak,
                  output_relative_l2=relative_l2, **cycles)
    (observed / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ref = commands.add_parser("prepare")
    for argument in ("config", "weights", "hidden", "output"):
        ref.add_argument(argument, type=Path)
    check = commands.add_parser("compare")
    check.add_argument("reference", type=Path)
    check.add_argument("observed", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.config, args.weights, args.hidden, args.output)
    else:
        compare(args.reference, args.observed)


if __name__ == "__main__":
    main()
