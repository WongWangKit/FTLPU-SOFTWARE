"""Capture a static PyTorch module and execute its verified Kernel via ModelSession."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "compiler/tools"))
sys.path.insert(1, str(ROOT / "compiler/tests"))
from device_target import sxm_architecture
from ftlpu_frontend import export_model
import model_evidence as proof
from package_execution import task_counters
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


def _run_tasks(run, out, tools, env, package, listing, target_name):
    """Run all device images together. Only the final ABI outputs reach the host."""
    log = run("package", "--package", package, listing, out, log_name="resident_stage_pair_runner")
    return _check_tasks(log, out, out, tools, env, target_name)


def task_programs(log, out, tools, env, target_name, *, task_count=None, session=None,
                  single_result=False):
    """Validate observed handoffs, then export each actual device program."""
    completed = task_counters(log, task_count=task_count, session=session, single_result=single_result)
    images = []
    for i in range(len(completed)):
        stage = out/f"task{i}"
        executed = proof.checked_file(stage/"actual.runtime.ftlpu")
        export_programs(_command(tools, env, stage), stage, executed, 0, target_name)
        images.append((executed, stage/"runtime_icu_programs/index.csv"))
    return images


def _check_tasks(log, src, out, tools, env, target_name):
    tasks = json.loads((src/"tasks.json").read_bytes())
    proof.require(tasks, "missing device tasks")
    evidence = task_programs(log, out, tools, env, target_name, task_count=len(tasks))
    images = []
    for task, programs in zip(tasks, evidence, strict=True):
        images.extend((src/task["image"], *programs))
    return log, len(tasks), [src/"tasks.json", *images]


def _runtime(build, target, out, names, expected_sxm):
    # Dashboard probes require FIFO. Standalone tests can explicitly request
    # the architecture from their hardware JSON, including mem-buffered.
    arch = sxm_architecture(target)
    proof.require(arch == expected_sxm, f"expected SXM {expected_sxm}, target specifies {arch}")
    build = Path(build).resolve()
    tools = {name: runner.executable(build, "Release", name) for name in names}
    for path in tools.values():
        proof.require(path.is_file(), f"missing device tool {path}")
    args = SimpleNamespace(build_dir=build, config="Release", suite="special", target_config=target)
    issues = runner.check_runtime_target(args, [], required_tools=tools.keys())
    proof.require(not issues, " / ".join(issues))
    out.mkdir(parents=True, exist_ok=False)
    env = runner.clean_environment(out)
    env = {k:v for k,v in env.items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=arch)
    return tools, env, arch


def run_device(module, inputs, *, build, target, out, state=None, attention_precision=None,
               connected=False, device_tasks=False, expected_sxm="fifo", sim_mode="full"):
    """Full returns ABI output files. Fast returns device statistics without numerical outputs."""
    if sim_mode not in ("full", "fast"):
        raise ValueError("expected sim_mode full or fast")
    out = Path(out).resolve()
    target = Path(target).resolve()
    config = json.loads(target.read_text(encoding="utf-8-sig"))
    connected = connected or device_tasks
    tools, env, arch = _runtime(build, target, out,
        ("opt", "compile", "package" if device_tasks else "stage", "export"), expected_sxm)
    export_model(module.eval(), out, example_inputs=tuple(inputs), backend_tool=tools["opt"],
                 state=state, attention_precision=attention_precision, materialize_inputs=True)
    source = out / "model.kernel.mlir"
    abi = json.loads((out / "bindings.json").read_bytes())
    listing = out / "inputs.txt"
    files = listing.read_text(encoding="utf8").splitlines()

    run = _command(tools, env, out)
    binary = out/("model.ftlpum" if device_tasks else "program.ftlpu")
    options = []
    if connected:
        logical = listing.rename(out / "logical_inputs.txt")
        options = ["--logical-inputs", logical, "--require-resolved-handoffs"]
    if device_tasks:
        options.extend(["--emit-device-tasks", "--device-task-inputs", listing])
    run("compile", "--input", source, "--input-stage", "kernel", "--output", out/"tasks.json" if device_tasks else binary,
        "--target-config", target, "--icu-compression", "raw-macro", "--verify-icu-issues", *options)
    if sim_mode == "fast":
        stats = out / "stats.json"
        flags = ["--sim-mode", sim_mode, "--stats-json", stats]
        if device_tasks:
            log = run("package", *flags, "--package", binary, listing, out,
                      log_name="resident_stage_pair_runner")
            _check_tasks(log, out, out, tools, env, config["target"]["name"])
        else:
            log = run("stage", *flags, binary, listing, out/"actual", log_name="compiled_stage_file_runner")
            executed = proof.checked_file(out/"actual.runtime.ftlpu")
            plan = json.loads((out / "program.ftlpu.resource_plan.json").read_bytes())
            export_programs(run, out, executed, plan["native_blocks"], config["target"]["name"])
        proof.require("host_operations=0" in log.split(), "missing device-only execution evidence")
        report = json.loads(proof.checked_file(stats).read_bytes())
        proof.require(report["mode"] == "fast" and not report["numerical_validation"]
                      and report["units"], "missing Fast timing evidence")
        return report
    trace = out/"runtime.pipeline.csv"
    if device_tasks:
        log, launches, programs = _run_tasks(run, out, tools, env, binary, listing, config["target"]["name"])
        blocks = 0
    else:
        log = run("stage", binary, listing, out/"actual", trace, log_name="compiled_stage_file_runner")
        executed = proof.checked_file(out/"actual.runtime.ftlpu")
        programs = [executed]
        plan = json.loads((out / "program.ftlpu.resource_plan.json").read_bytes())
        blocks = plan["native_blocks"]
        launches = blocks or 1
        export_programs(run, out, executed, blocks, config["target"]["name"])
    proof.require({w for w in log.split() if w.startswith("sxm_architecture=")}
                  == {f"sxm_architecture={arch}"}, "runtime target mismatch")
    proof.require("host_operations=0" in log.split(), "missing device-only execution evidence")
    stats = dict(word.split("=", 1) for word in log.split() if "=" in word)
    pages = blocks
    if connected:
        graph = json.loads((out / "graph_plan.json").read_bytes())
        pages = len(graph["weight_page_placements"])
    # A connected executable has a launch plus an epoch for each distinct
    # page-ready event. Multiple page transfers can share the same event.
    epochs = int(stats["execution_epochs"])
    proof.require(launches <= epochs <= launches + (pages if connected else 0),
                  "inconsistent device launches")
    proof.require(int(stats["weight_page_prefetches"]) == pages, "incomplete weight uploads")
    proof.trace(trace)
    prefix = "output" if device_tasks else "actual."
    outputs = [proof.checked_file(out/f"{prefix}{i}.bin") for i in range(len(abi["outputs"]))]
    artifacts = [out/"capture.pt2", out/"capture_signature.json", source, out/"bindings.json", binary, *programs, trace, *outputs]
    if connected:
        artifacts.append(out/"graph_plan.json")
    runner.write_json(out/"execution.json", dict(
        sxm_architecture=arch,
        source="torch.export", native_blocks=blocks, weight_pages=pages, execution_epochs=epochs, target=runner.digest(target),
        tools={k:runner.digest(v) for k,v in tools.items()},
        inputs=[runner.digest(Path(f)) for f in files],
        physical_inputs=[runner.digest(out/f) for f in listing.read_text(encoding="utf8").splitlines()],
        device_tasks=launches if device_tasks else 0,
        artifacts={p.relative_to(out).as_posix():runner.digest(p) for p in artifacts}))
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
    """Cover each logical state by disjoint, contiguous physical row ranges."""
    states = _states(abi)
    if graph is None:
        proof.require(count == len(abi["operands"]), "expected direct ABI inputs")
    mapped = {}
    occupied = set()
    for name, (logical, output, dtype) in states.items():
        operand = abi["operands"][logical]["sources"][0]
        shape = operand["shape"]
        element = {"torch.float32": "f32", "torch.bfloat16": "bf16", "torch.float16": "f16"}.get(operand["dtype"])
        proof.require(element and shape and dtype == "tensor<" + "x".join([*map(str, shape), element]) + ">",
                      "unsupported state element type or incompatible kernel shape")
        width = 4 if element == "f32" else 2
        if graph is None:
            sources = [dict(binding_index=logical, source_offset=0, source_contiguous=True,
                            dtype=element, shape=shape)]
        else:
            sources = [s for s in graph["input_sources"] if s["logical_argument"] == logical]
            proof.require(graph["external_output_indices"][output] == output, "non-identity state output")
        parts = []
        cursor = 0
        for source in sorted(sources, key=lambda s: s["source_offset"]):
            binding, dims = source["binding_index"], source["shape"]
            proof.require(type(binding) is int and 0 <= binding < count and binding not in occupied
                          and source["source_contiguous"] is True and source["source_offset"] == cursor
                          and source["dtype"] == element and dims and dims[0] > 0 and dims[1:] == shape[1:],
                          "invalid physical state segment or overlapping state inputs")
            parts.append((binding, cursor * width, math.prod(dims) * width))
            cursor += math.prod(dims)
            occupied.add(binding)
        proof.require(cursor == math.prod(shape), "incomplete physical state coverage")
        mapped[name] = parts, output, dtype
    return mapped


def _ddr_words(path, direction, width):
    words = {}
    with proof.checked_file(path).open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            base, count = int(row["ddr_address"]), int(row["words"])
            proof.require(row["direction"] in ("store", "load"), "invalid transfer direction")
            if row["direction"] != direction:
                continue
            proof.require(count > 0 and base >= 0 and base % width == 0,
                          "invalid DDR transfer")
            words.setdefault(int(row["binding"]), set()).update(range(base, base + count * width, width))
    return words


def verify_state_handoff(first, second, *continuations, build, target, out, expected_sxm="fifo"):
    """Replay checked device runs on shared DDR, without host state injection."""
    sources = [Path(x).resolve() for x in (first, second, *continuations)]
    target, out = Path(target).resolve(), Path(out).resolve()
    packages = [(src/"model.ftlpum").is_file() for src in sources]
    proof.require(all(packages) or (len(sources) == 2 and not any(packages)),
                  "longer state chains require device packages for all steps")
    tool = "package" if all(packages) else "stage"
    config = json.loads(target.read_text(encoding="utf-8-sig"))
    tools, env, arch = _runtime(build, target, out, (tool, "export"), expected_sxm)
    env["FTLPU_FILE_RUNNER_TRACE_DDR_STORE_IMEM"] = "1"
    stages = []
    for step, src in enumerate(sources):
        directory = out/(("producer", "consumer")[step] if len(sources) == 2 else f"step{step}")
        meta = json.loads((src/"execution.json").read_bytes())
        # Earlier execution records were exclusively FIFO.
        proof.require(meta.get("sxm_architecture", "fifo") == arch, "state replay SXM mismatch")
        if tool == "package":
            proof.require({"model.ftlpum", "tasks.json"} <= meta["artifacts"].keys(), "missing verified package")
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
    prefix = "output" if tool == "package" else "actual."
    links = []
    for a, b in zip(stages, stages[1:]):
        proof.require(a.states.keys() == b.states.keys(), "different state names")
        edges = {}
        offsets = {}
        for name, (_, send, dtype) in a.states.items():
            parts, _, required = b.states[name]
            proof.require(dtype == required and send not in edges.values(), "inconsistent state signature")
            # Compare the saved reference bytes only. The replay uses the
            # compiler's physical bindings and device-side DMA for every part.
            result = memoryview((a.src/f"{prefix}{send}.bin").read_bytes())
            proof.require(len(result) == sum(size for _, _, size in parts), "incorrect device state size")
            for recv, offset, size in parts:
                proof.require(recv not in edges and b.files[recv].read_bytes() == result[offset:offset+size],
                              "state reference does not match preceding device output")
                edges[recv] = send
                offsets[recv] = offset
                b.files[recv] = f"@ddr:{send}:{offset}"
        links.append((edges, offsets))
    options = []
    for stage in stages:
        listing = stage.dst/"inputs.txt"
        listing.write_text("".join(f"{f}\n" for f in stage.files), encoding="utf8")
        if tool == "package":
            options.extend([stage.src/"model.ftlpum", listing, stage.dst])
        else:
            options.extend([stage.src/"program.ftlpu", listing, stage.dst/"actual", stage.dst/"runtime.pipeline.csv"])
    log = _command(tools, env, out)(tool, "--package" if tool == "package" else "--handoff", *options)
    proof.require([w for w in log.split() if w.startswith("sxm_architecture=")]
                  == [f"sxm_architecture={arch}"] * len(stages), "inconsistent SXM architecture")
    if tool == "stage":
        proof.require([w for w in log.split() if w.startswith("host_operations=")] ==
                      ["host_operations=0"]*len(stages), "unexpected host operation in DDR replay")
    topology = config["topology"]
    width = topology["tiles_per_slice"] * topology["lanes_per_tile"] * config["mem"]["bytes_per_lane"]
    checks = []
    for a, b, (edges, offsets) in zip(stages[:-1], stages[1:], links, strict=True):
        stored = _ddr_words(a.dst/"actual.ddr_handoff.tsv", "store", width)
        loaded = _ddr_words(b.dst/"actual.ddr_handoff.tsv", "load", width)
        proof.require(set(stored) == set(edges.values()) and loaded.keys() == edges.keys()
                      and all(loaded[i] <= stored[o] for i, o in edges.items()), "DDR word source mismatch")
        with (a.dst/"actual.ddr_store_icu.tsv").open(encoding="utf8", newline="") as f:
            dma = {int(r["binding"]) for r in csv.DictReader(f, delimiter="\t")
                   if r["queue"] == "C2C.DMA" and int(r["queue_issued"]) > 0}
        proof.require(dma == stored.keys(), "missing DMA store ICU")
        checks.append(dict(edges=edges, byte_offsets=offsets,
                           unique_load_words={i: len(words) for i, words in loaded.items()}))
    task_logs = log.split("sxm_architecture=")[1:]
    for step, stage in enumerate(stages):
        proof.trace(stage.dst/"runtime.pipeline.csv")
        if tool == "package":
            _check_tasks(task_logs[step], stage.src, stage.dst, tools, env, config["target"]["name"])
        else:
            export_programs(_command(tools, env, stage.dst), stage.dst,
                            proof.checked_file(stage.dst/"actual.runtime.ftlpu"),
                            stage.meta["native_blocks"], config["target"]["name"])
        for index in range(stage.outputs):
            name = f"{prefix}{index}.bin"
            proof.require(runner.digest(stage.dst/name) == stage.meta["artifacts"][name],
                          f"DDR replay differs from device reference for {stage.dst.name}/{name}")
    runner.write_json(out/"handoff.json", dict(
        sxm_architecture=arch,
        target=runner.digest(target), tools={k: runner.digest(v) for k, v in tools.items()},
        executions=[runner.digest(src/"execution.json") for src in sources],
        states=sorted(stages[0].states), vector_bytes=width, outputs_identical=True,
        **(checks[0] if len(checks) == 1 else {"handoffs": checks})))
