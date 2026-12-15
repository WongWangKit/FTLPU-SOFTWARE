"""Compare recorded H3 Encoder RoPE runs from minimax_h3_text_encoder_qkv_test.py."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(case):
    execution = case
    receipt = case / "execution_equivalence.json"
    if receipt.exists():
        evidence = read(receipt)
        execution = (case.parent / evidence["executed_case"]).resolve()
        if execution.parent != case.parent.resolve():
            raise ValueError(f"Invalid execution source for {case}")
        for directory in (case, execution):
            if sha(directory / "test.ftlpu") != evidence["raw_program_sha256"]:
                raise ValueError(f"{directory} raw program changed since execution")
            binaries = (directory / "inputs.txt").read_text().splitlines()
            if [sha(Path(p)) for p in binaries] != evidence["physical_inputs_sha256"]:
                raise ValueError(f"{directory} physical inputs differ from the execution")
    report = read(execution / "summary.json")
    if report["status"] != "passed":
        raise ValueError(f"{execution} has status {report['status']}")
    if receipt.exists() and report["target_sha256"] != evidence["target_sha256"]:
        raise ValueError(f"{execution} target differs from the compiled target")
    graph = read(case / "graph.json")
    plan = read(case / "graph_plan.json")
    selections = {s["node"]: s for s in plan["strategy_selections"]
                  if s["selected"] in ("packed_head_rows", "feature_word_view")}
    runtime = report["runtime"]
    usage = report["compute_utilization"]
    transfers = plan["linker_mem_transports"]
    rope = [t for t in transfers if t["phase"].startswith(("q.rope.", "k.rope."))]
    local_reads = sum(a["decision"] == "native_local_read_peer_copy"
                      for node in plan["nodes"] if node["name"].startswith(("q.rope.", "k.rope."))
                      for a in node.get("access_plans", []))
    inputs = [sha(Path(c["file"])) for c in graph["constants"]]
    outputs = {tag: sha(execution / f"actual.{index}.bin")
               for index, tag in enumerate(("q", "k", "v"))}
    inclusive = usage["input_to_output_ready"]
    idle_wait = usage["compute_window"]["idle_page_wait_cycles"]
    net_cycles = inclusive["cycles"] - idle_wait
    net = {unit: inclusive[unit] * inclusive["cycles"] / net_cycles for unit in ("mxm", "vxm")}
    handoffs = plan.get("planar_handoffs", [])
    symbolic = case / "plan.mlir"
    return dict(graph_nodes=len(graph["nodes"]), rope_local_reads=local_reads,
                symbolic_plan=sha(symbolic) if symbolic.is_file() else None,
                executed_case=execution.name, planar_handoffs=handoffs, numeric=report["outputs"],
                selections=selections, inputs=inputs,
                target=report["target_sha256"], weights=report["subset_sha256"],
                outputs=outputs, program=sha(case / "test.ftlpu"),
                runtime_program=sha(execution / "actual.runtime.ftlpu"),
                pipeline=sha(execution / "runtime.pipeline.csv"),
                rope_transfer_records=len(rope), rope_vectors=sum(t["vectors"] for t in rope),
                transfer_records=len(transfers), output_ready_cycle=runtime["output_ready_cycle"],
                readback_cycles=runtime["diagnostic_readback_cycles"],
                page_wait_cycles=runtime["weight_page_runtime_wait_cycles"],
                inclusive=inclusive, excluding_idle_page_wait=dict(cycles=net_cycles, **net),
                compute_window=usage["compute_window"], mxm_count=usage["mxm_count"],
                vxm_slots=usage["vxm_control_slots"], logical_macs=usage["logical_macs"],
                logical_macs_by_op=usage["logical_macs_by_op"],
                useful_mac_fraction_when_issued=usage["mxm_useful_fraction_when_issued"],
                useful_mac_utilization=usage["mxm_useful_mac_utilization"])


def compare_runs(root, tokens, candidate):
    before, direct, reshape = [collect(root / f"s{tokens}_{suffix}") for suffix in
                               ("before_direct", f"{candidate}_direct", f"{candidate}_reshape")]
    for key in ("inputs", "target", "weights", "outputs"):
        if not before[key] == direct[key] == reshape[key]:
            raise ValueError(f"S{tokens} differs in {key}")
    if reshape["graph_nodes"] != direct["graph_nodes"] + 4:
        raise ValueError(f"S{tokens} is missing the four extra layout views")
    if set(direct["selections"]) != {"q_norm", "k_norm", "q.rope", "k.rope"}:
        raise ValueError(f"S{tokens} did not recognize both Q and K layout edges")
    if candidate in {"handoff", "plan", "public"}:
        for path in ("q.rope.", "k.rope."):
            edges = [e for e in direct["planar_handoffs"] if e["consumer"].startswith(path)]
            if not any(e["planned_before_allocation"] and e["requested"] == "shared_peer"
                       for e in edges):
                raise ValueError(f"S{tokens} lacks a planned shared handoff for {path}")
    if candidate in {"plan", "public"} and (not direct["symbolic_plan"] or
                                           direct["symbolic_plan"] != reshape["symbolic_plan"]):
        raise ValueError(f"S{tokens} layout-only reshapes changed the symbolic plan")
    for key in ("selections", "planar_handoffs", "program", "runtime_program", "output_ready_cycle",
                "rope_vectors", "transfer_records"):
        if direct[key] != reshape[key]:
            raise ValueError(f"S{tokens} changed {key} after equivalent reshapes")
    baseline_view = root / f"s{tokens}_before_reshape_compile"
    comparison = dict(status="passed", cycles_saved=before["output_ready_cycle"]-direct["output_ready_cycle"],
                      before=before, direct=direct, reshape=reshape)
    if (baseline_view / "test.ftlpu").exists():
        comparison["baseline_reshape_compile"] = dict(
            graph_nodes=len(read(baseline_view / "graph.json")["nodes"]),
            same_program_as_before_direct=sha(baseline_view / "test.ftlpu") == before["program"])
    return comparison


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, required=True)
    cli.add_argument("--candidate", default="plan")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--tokens", nargs="+", type=int, default=[8, 320])
    args = cli.parse_args()
    comparison = {f"s{n}": compare_runs(args.results, n, args.candidate) for n in args.tokens}
    (args.output or args.results / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print({name: value["cycles_saved"] for name, value in comparison.items()})
