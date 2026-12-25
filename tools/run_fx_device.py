"""Capture a static PyTorch module and execute its verified Kernel via ModelSession."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "compiler/tools"))
from ftlpu_frontend import export_model
import model_evidence as proof
import run_model_tests as runner


class Scores(torch.nn.Module):
    def forward(self, query, key):
        return query.float() @ key.t().float()


def export_programs(run, out, executed, blocks, target_name):
    """Export each executed launch. Ingress programs belong to the whole session."""
    root = out / "runtime_icu_programs"
    rows = []
    for i in range(blocks or 1):
        folder = root / f"block_{i}" if blocks else root
        options = ["--native-block", i] if blocks else []
        if not i:
            options.extend(["--pre-execution-dir", out / "actual.pre_execution"])
        run("export", executed, folder, "--compute-imem-segments", *options, log_name=f"export_{i}")
        proof.icu(folder / "index.csv", target=target_name)
        if blocks:
            with (folder / "index.csv").open(newline="", encoding="utf-8-sig") as src:
                for row in csv.DictReader(src):
                    row["file"] = f"{folder.name}/{row['file']}"
                    rows.append(dict(block=i, **row))
    if blocks:
        with (root / "index.csv").open("w", newline="", encoding="utf8") as dst:
            writer = csv.DictWriter(dst, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def _command(tools, env, out):
    def run(name, *options, log_name=None):
        cmd = [str(tools[name]), *map(str, options)]
        result = subprocess.run(cmd, env=env, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out/f"{log_name or name}.log").write_bytes(result.stdout)
        if result.returncode:
            raise RuntimeError(f"{name} failed: {result.stdout[-1500:].decode(errors='replace')}")
        return result.stdout.decode(errors="replace")
    return run


def run_device(module, inputs, *, build, target, out, state=None, attention_precision=None, connected=False):
    """Return actual output files in ABI order. The caller must check numerical results."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    target = Path(target).resolve()
    config = json.loads(target.read_text(encoding="utf-8-sig"))
    arch = config["sxm"]["transpose_architecture"]
    proof.require(arch == "fifo", "model regression requires FIFO")
    tools = {name: runner.executable(Path(build).resolve(), "Release", name)
             for name in ("opt", "compile", "stage", "export")}
    args = SimpleNamespace(build_dir=Path(build).resolve(), config="Release", suite="special", target_config=target)
    issues = runner.check_runtime_target(args, [], required_tools=tools.keys())
    proof.require(not issues, " / ".join(issues))
    env = runner.clean_environment(out)
    env = {k:v for k,v in env.items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=arch)
    export_model(module.eval(), out, example_inputs=tuple(inputs), backend_tool=tools["opt"],
                 state=state, attention_precision=attention_precision, materialize_inputs=True)
    source = out / "model.kernel.mlir"
    abi = json.loads((out / "bindings.json").read_bytes())
    listing = out / "inputs.txt"
    files = listing.read_text(encoding="utf8").splitlines()

    run = _command(tools, env, out)
    binary = out/"program.ftlpu"
    options = []
    if connected:
        logical = listing.rename(out / "logical_inputs.txt")
        options = ["--logical-inputs", logical, "--require-resolved-handoffs"]
    run("compile", "--input", source, "--input-stage", "kernel", "--output", binary,
        "--target-config", target, "--icu-compression", "raw-macro", "--verify-icu-issues", *options)
    trace = out/"runtime.pipeline.csv"
    log = run("stage", binary, listing, out/"actual", trace, log_name="compiled_stage_file_runner")
    proof.require(f"sxm_architecture={arch}" in log.split(), "runtime target mismatch")
    proof.require("host_operations=0" in log.split(), "missing device-only execution evidence")
    executed = proof.checked_file(out/"actual.runtime.ftlpu")
    plan = json.loads((out / "program.ftlpu.resource_plan.json").read_bytes())
    blocks = plan["native_blocks"]
    stats = dict(word.split("=", 1) for word in log.split() if "=" in word)
    pages = blocks
    if connected:
        graph = json.loads((out / "graph_plan.json").read_bytes())
        pages = len(graph["weight_page_placements"])
    # A connected executable has a launch plus an epoch for each distinct
    # page-ready event. Multiple page transfers can share the same event.
    epochs = int(stats["execution_epochs"])
    launches = blocks or 1
    proof.require(launches <= epochs <= launches + (pages if connected else 0),
                  "inconsistent device launches")
    proof.require(int(stats["weight_page_prefetches"]) == pages, "incomplete weight uploads")
    proof.trace(trace)
    export_programs(run, out, executed, blocks, config["target"]["name"])
    outputs = [proof.checked_file(out/f"actual.{i}.bin") for i in range(len(abi["outputs"]))]
    artifacts = [out/"capture.pt2", out/"capture_signature.json", source, out/"bindings.json", binary, executed, trace, *outputs]
    if connected:
        artifacts.append(out/"graph_plan.json")
    runner.write_json(out/"execution.json", dict(
        source="torch.export", native_blocks=blocks, weight_pages=pages, execution_epochs=epochs, target=runner.digest(target),
        tools={k:runner.digest(v) for k,v in tools.items()},
        inputs=[runner.digest(Path(f)) for f in files],
        physical_inputs=[runner.digest(out/f) for f in listing.read_text(encoding="utf8").splitlines()],
        artifacts={p.name:runner.digest(p) for p in artifacts}))
    return outputs


def _states(abi):
    """Match only named, whole-tensor state edges with reciprocal ABI indices."""
    result = {}
    for operand in abi["operands"]:
        if "state_output" not in operand:
            continue
        index, output = operand["index"], operand["state_output"]
        proof.require(0 <= output < len(abi["outputs"]), "invalid state output")
        target = abi["outputs"][output]
        proof.require(operand["transform"] == "identity" and len(operand["sources"]) == 1
                      and target.get("state_input") == index and operand["type"] == target["kernel_type"],
                      "inconsistent state bindings")
        source, = operand["sources"]
        name = source["name"]
        proof.require(name not in result and source["shape"] == target["export_shape"]
                      and source["dtype"] == target["export_dtype"], "invalid state signature")
        result[name] = (index, output, operand["type"])
    proof.require(result, "missing named state")
    return result


def _physical_states(abi, graph, count):
    """Map logical state arguments to whole physical DDR input bindings."""
    states = _states(abi)
    if graph is None:
        proof.require(count == len(abi["operands"]), "expected direct ABI inputs")
        return states
    mapped = {}
    for name, (logical, output, dtype) in states.items():
        sources = [s for s in graph["input_sources"] if s["logical_argument"] == logical]
        proof.require(len(sources) == 1, "state must have exactly one physical input")
        source, = sources
        operand = abi["operands"][logical]["sources"][0]
        binding = source["binding_index"]
        proof.require(type(binding) is int and 0 <= binding < count and source["source_contiguous"]
                      and source["source_offset"] == 0 and source["shape"] == operand["shape"]
                      and dtype == "tensor<" + "x".join([*map(str, source["shape"]), source["dtype"]]) + ">"
                      and graph["external_output_indices"][output] == output,
                      "state does not have an identity physical binding")
        mapped[name] = binding, output, dtype
    proof.require(len({v[0] for v in mapped.values()}) == len(mapped), "aliased state inputs")
    return mapped


def _ddr_words(path, direction, width):
    words = {}
    with proof.checked_file(path).open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            base, count = int(row["ddr_address"]), int(row["words"])
            proof.require(row["direction"] == direction and count > 0 and base >= 0 and base % width == 0,
                          "invalid DDR transfer")
            words.setdefault(int(row["binding"]), set()).update(range(base, base + count * width, width))
    return words


def verify_state_handoff(first, second, *, build, target, out):
    """Replay two previously checked device runs on shared DDR, without host state injection."""
    first, second, target, out = (Path(x).resolve() for x in (first, second, target, out))
    config = json.loads(target.read_text(encoding="utf-8-sig"))
    arch = config["sxm"]["transpose_architecture"]
    proof.require(arch == "fifo", "model regression requires FIFO")
    tools = {k: runner.executable(Path(build).resolve(), "Release", k) for k in ("stage", "export")}
    out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in runner.clean_environment(out).items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=arch,
               FTLPU_FILE_RUNNER_TRACE_DDR_STORE_IMEM="1")
    stages = []
    for src, directory in ((first, out/"producer"), (second, out/"consumer")):
        meta = json.loads((src/"execution.json").read_bytes())
        proof.require(meta["target"] == runner.digest(target) and meta["source"] == "torch.export",
                      "wrong target or source")
        for name, digest in meta["artifacts"].items():
            proof.require(runner.digest(src/name) == digest, f"changed artifact {name}")
        abi = json.loads((src/"bindings.json").read_bytes())
        files = [(src/name).resolve() for name in (src/"inputs.txt").read_text(encoding="utf8").splitlines()]
        physical = meta.get("physical_inputs", meta["inputs"])
        proof.require([runner.digest(f) for f in files] == physical, "changed ABI inputs")
        graph = None
        if (src/"graph_plan.json").exists():
            proof.require("graph_plan.json" in meta["artifacts"], "missing verified physical ABI")
            graph = json.loads((src/"graph_plan.json").read_bytes())
            logical = (src/"logical_inputs.txt").read_text(encoding="utf8").splitlines()
            proof.require([runner.digest(src/f) for f in logical] == meta["inputs"], "changed logical inputs")
        directory.mkdir()
        stages.append(SimpleNamespace(src=src, dst=directory, files=files, meta=meta,
                                      states=_physical_states(abi, graph, len(files)), outputs=len(abi["outputs"])))
    a, b = stages
    proof.require(a.states.keys() == b.states.keys(), "different state names")
    edges = {}
    for name, (_, send, dtype) in a.states.items():
        recv, _, required = b.states[name]
        proof.require(dtype == required and recv not in edges and send not in edges.values()
                      and 0 <= recv < len(b.files) and
                      b.meta.get("physical_inputs", b.meta["inputs"])[recv] == a.meta["artifacts"][f"actual.{send}.bin"],
                      "state reference does not match preceding device output")
        edges[recv] = send
        b.files[recv] = f"@ddr:{send}:0"
    options = []
    for stage in stages:
        listing = stage.dst/"inputs.txt"
        listing.write_text("".join(f"{f}\n" for f in stage.files), encoding="utf8")
        options.extend([stage.src/"program.ftlpu", listing, stage.dst/"actual", stage.dst/"runtime.pipeline.csv"])
    log = _command(tools, env, out)("stage", "--handoff", *options)
    for field, expected in (("host_operations", "0"), ("sxm_architecture", arch)):
        proof.require([w.split("=", 1)[1] for w in log.split() if w.startswith(field+"=")] == [expected]*2,
                      f"inconsistent {field} in state replay")
    topology = config["topology"]
    width = topology["tiles_per_slice"] * topology["lanes_per_tile"] * config["mem"]["bytes_per_lane"]
    stored = _ddr_words(a.dst/"actual.ddr_handoff.tsv", "store", width)
    loaded = _ddr_words(b.dst/"actual.ddr_handoff.tsv", "load", width)
    proof.require(set(stored) == set(edges.values()) and loaded.keys() == edges.keys()
                  and all(loaded[i] <= stored[o] for i, o in edges.items()), "DDR word source mismatch")
    with (a.dst/"actual.ddr_store_icu.tsv").open(encoding="utf8", newline="") as f:
        dma = {int(r["binding"]) for r in csv.DictReader(f, delimiter="\t")
               if r["queue"] == "C2C.DMA" and int(r["queue_issued"]) > 0}
    proof.require(dma == stored.keys(), "missing DMA store ICU")
    for stage in stages:
        proof.trace(stage.dst/"runtime.pipeline.csv")
        export_programs(_command(tools, env, stage.dst), stage.dst,
                        proof.checked_file(stage.dst/"actual.runtime.ftlpu"),
                        stage.meta["native_blocks"], config["target"]["name"])
        for index in range(stage.outputs):
            name = f"actual.{index}.bin"
            proof.require(runner.digest(stage.dst/name) == stage.meta["artifacts"][name],
                          f"DDR replay differs from device reference for {stage.dst.name}/{name}")
    runner.write_json(out/"handoff.json", dict(
        target=runner.digest(target), tools={k: runner.digest(v) for k, v in tools.items()},
        executions=[runner.digest(src/"execution.json") for src in (first, second)],
        edges=edges, states=sorted(a.states), vector_bytes=width, outputs_identical=True,
        unique_load_words={i: len(words) for i, words in loaded.items()}))
