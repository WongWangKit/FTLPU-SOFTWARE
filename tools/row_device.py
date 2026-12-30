"""Execute the compiler's row calls in order. Only C++ binds and assembles tensors."""
import json
import os
import row_timing
import row_checkpoint
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

from run_fx_device import _command, proof, runner, task_programs
from package_execution import simulation_options, task_counters
from ftlpu_frontend.bundle import validate_bundle, write_json
from ftlpu_frontend.pipeline import backend_arguments

require = proof.require
digest = runner.digest


def read(path):
    return json.loads(path.read_bytes())


def _layout(manifest, archive):
    if manifest["format"] == "ftlpu.row_program.v1":
        roles = ["ffn"] * len(manifest["requests"])
        sessions = []
    else:
        require(manifest["format"] == "projected-row-program-v1", "unsupported row manifest")
        graph = archive / "program/program.json"
        require(digest(graph) == manifest["program_sha256"], "changed logical calls")
        plan = read(graph)
        roles = [call["kind"] for call in plan["calls"]]
        sessions = plan.get("sessions", [])
    require(roles, "row program has no work")
    return roles, sessions


def groups(manifest, archive):
    """Replay the declared invocations and exact resident boundaries."""
    return _groups(*_layout(manifest, archive))


def _groups(roles, sessions):
    first = 0
    for session in sessions:
        start, count = session["first"], session["count"]
        require(type(start) is int and type(count) is int and 0 <= first <= start
                and 1 <= count <= 64 and start + count <= len(roles), "invalid row session")
        for i in range(first, start):
            yield i, 1
        yield start, count
        first = start + count
    for i in range(first, len(roles)):
        yield i, 1


def selected_groups(dispatch, selection, identity):
    """Preserve the C++ dependency closure. Never truncate a resident session."""
    if selection is None:
        yield from dispatch
        return
    require(selection["format"] == "row-output-selection-v1" and selection["identity"] == identity,
            "wrong row selection")
    indices = [item["call"] for item in selection["calls"]]
    require(indices and all(type(i) is int for i in indices) and indices == sorted(set(indices)),
            "invalid selected calls")
    needed = set(indices)
    for first, count in dispatch:
        subset = [i for i in range(first, first+count) if i in needed]
        if len(subset) == count:
            yield first, count
        else:
            # These calls have independent C++ packages. A partial session
            # cannot reuse its resident aliases or the linked cost estimate.
            for i in subset:
                yield i, 1
        needed.difference_update(subset)
    require(not needed, "selection references absent row calls")


def replay_args(bundle, target, results=None):
    report = read(bundle/"report.json")
    stage, = (s for s in report["stages"] if s["stage"] == "backend")
    require(report["status"] == stage["status"] == "passed" and
            stage.get("row_program") == "row_program.json", "unverified row bundle")
    # Never execute a command from the saved report. The compiler authenticates
    # policy, logical sources, target and template hashes on every rebind.
    flags = stage["command"]
    settings = {"target_config": target}
    for key in ("sxm_architecture", "icu_compression", "mxm_execution", "projection_paging"):
        option = "--"+key.replace("_", "-")
        if option in flags:
            require(flags.count(option) == 1, "duplicate backend option")
            settings[key] = flags[flags.index(option)+1]
    return ["--input-stage", "kernel", "--input", bundle/"model.kernel.mlir",
            "--input-row-program", bundle/"row_program.json", "--logical-inputs",
            bundle/"logical_inputs.txt", *(["--row-results", results] if results is not None else []),
            *backend_arguments("ftlpu-compile", settings)]


def bound(root, first, count, identity):
    """Consume only the package returned for this binding, never a stale operand."""
    calls = [root] if count == 1 else [root/str(i) for i in range(first, first+count)]
    tasks = [read(entry/"row_launch.json") for entry in calls]
    require(all(t["format"] == "row-launch-v1" and t["call"] == first+j and
                t["identity"] == identity and t["output_bytes"] > 0
                for j, t in enumerate(tasks)), "invalid row receipt")
    if count == 1:
        launch, = tasks
        package, listing = Path(launch["package"]), Path(launch["inputs"])
        expected = launch["physical_sha256"]
    else:
        batch = read(root/"row_batch.json")
        directory = root/"session"
        expected_requests = [{"call": first+i, "file": f"{first+i}/row_launch.json",
                              "sha256": digest(child/"row_launch.json")} for i, child in enumerate(calls)]
        require(batch["format"] == "row-session-batch-v1" and batch["identity"] == identity
                and (batch["first"], batch["count"]) == (first, count)
                and batch["requests"] == expected_requests and batch["session"] == "session/row_session.json"
                and batch["session_sha256"] == digest(directory/"row_session.json"),
                "missing linked session")
        launch = read(directory/"row_session.json")
        require(launch["format"] == "row-session-v1" and launch["standalone"] is False
                and [(x["call"], x["request_sha256"], x["receipt_sha256"]) for x in launch["calls"]] ==
                [(t["call"], t["request_sha256"], digest(child/"binding.json"))
                 for t, child in zip(tasks, calls, strict=True)], "session order changed")
        package, listing = directory/"model.ftlpum", directory/"inputs.txt"
        expected = [x["sha256"] for x in launch["uploads"]]
    require(digest(package) == launch["package_sha256"], "changed row package")
    files = listing.read_text(encoding="utf8").splitlines()
    if count > 1:
        require(files and files.pop(0) == "@row-session-v1", "invalid session input list")
    require(files and [digest(listing.parent/x) for x in files] == expected, "changed row input")
    return package, listing, calls, tasks


def execute(bundle, target, out, tools, env, output_starts=None, previous=None):
    """The numerical path checks all transfers and outputs without reporting occupancy."""
    tracing = env.get("FTLPU_PACKAGE_TRACE", "full") == "full"
    require(tracing or previous is None, "archive reuse requires full traces")
    results = out/"results"
    results.mkdir()
    manifest = read(bundle/"row_program.json")
    flags = replay_args(bundle, target, results)
    selection = None
    extra = []
    if output_starts is not None:
        require(output_starts and all(x.isascii() and x.isdecimal() for x in output_starts.split(",")),
                "expected comma-separated row starts")
        extra = ["--row-output-starts", output_starts]
        _command(tools, env, out)("compile", *replay_args(bundle, target), *extra,
                                  "--output", out/"selection", log_name="selection")
        selection = read(out/"selection/row_selection.json")
    roles, sessions = _layout(manifest, bundle/"row_program.json.d")
    dispatch = list(selected_groups(_groups(roles, sessions), selection, manifest["identity"]))
    run_id = row_checkpoint.begin(out, previous, bundle, target, tools, dispatch, output_starts)
    hardware = read(target)
    label = hardware["target"]["name"]
    units = row_timing.capacity(hardware)
    measured = []
    for first, count in dispatch:
        stage = out/f"launch-{first}"
        stage.mkdir()
        run = _command(tools, env, stage)
        with tempfile.TemporaryDirectory(dir=stage) as tmp:
            request = Path(tmp)/"request"
            run("compile", *flags, "--row-call", first, "--row-count", count, "--output", request)
            package, listing, calls, tasks = bound(request, first, count, manifest["identity"])
            if count > 1:
                shutil.copyfile(package.parent/"row_session.json", stage/"row_session.json")
            signature = row_checkpoint.signature(run_id, stage, calls, tasks)
            restored = row_checkpoint.restore(previous, stage, tasks, signature)
            if restored is None:
                log = run("package", "--package", package, listing, stage)
            else:
                log = (stage/"package.log").read_bytes().decode(errors="replace")
            contract = dict(single_result=True, task_count=count if count > 1 else None,
                            session=read(stage/"row_session.json") if count > 1 else None)
            if tracing:
                proof.trace(stage/"runtime.pipeline.csv")
                evidence = task_programs(log, stage, tools, env, label, **contract)
            else:
                require(not (stage/"runtime.pipeline.csv").exists(),
                        "the package runner ignored FTLPU_PACKAGE_TRACE=off")
                counters = task_counters(log, **contract)
            for j, (src, task) in enumerate(zip(calls, tasks, strict=True)):
                output = stage/f"output{j}.bin"
                require(output.stat().st_size == task["output_bytes"], "wrong result length")
                dst = results/str(task["call"])
                dst.mkdir()
                if (src/"binding.json").is_file():
                    shutil.copyfile(src/"binding.json", dst/"binding.json")
                shutil.copyfile(src/"row_launch.json", dst/"row_launch.json")
                output.rename(dst/"output0.bin")
            kinds = set(roles[first:first+count])
            role = roles[first] if len(kinds) == 1 else "mixed"
            if not tracing:
                measured.append({"first": first, "count": count, "role": role,
                                 "package_sha256": digest(package), "execution_source": "cmodel",
                                 "signature": signature, "counters": counters})
                continue
            activity = {}
            measured.append({"first": first, "count": count, "package_sha256": digest(package),
                             "timing": row_timing.raw_timing(stage, tasks, units, activity=activity),
                             "pipeline": str((stage/"runtime.pipeline.csv").relative_to(out)),
                             "tasks": [{"runtime_sha256": digest(image), "icu_index_sha256": digest(index),
                                        "icu": str(index.relative_to(out))} for image, index in evidence]})
            row_checkpoint.finish(stage, results, tasks, signature, measured[-1], restored)
            # Keep the v1 checkpoint stable. Recompute this breakdown from
            # the authenticated pipeline even when replaying an old result.
            measured[-1]["role"] = role
            measured[-1]["activity"] = activity
            measured[-1]["execution_source"] = "cmodel" if restored is None else "checked_archive"
    final = out/"assembled"
    _command(tools, env, out)("compile", *flags, *extra, "--assemble-rows", "--output", final)
    assembly = read(final/"assembly.json")
    complete = selection is None
    if not complete:
        require(assembly["selection_sha256"] == digest(out/"selection/row_selection.json") and
                assembly["rows"] == selection["rows"] and not (final/"output0.bin").exists(),
                "selected row closure changed during execution")
    output = final/("output0.bin" if complete else "selected.bin")
    require(assembly["format"] == ("logical-row-results-v1" if complete else "selected-row-results-v1")
            and assembly["identity"] == manifest["identity"]
            and digest(output) == assembly["output_sha256"], "wrong assembled result")
    fresh = sum(item["execution_source"] == "cmodel" for item in measured)
    record = dict(device_execution=bool(fresh), new_device_launches=fresh,
                  verified_archived_launches=len(measured)-fresh,
                  reused_from=str(previous) if previous else None,
                  numerical_verification="not_requested",
                  identity=manifest["identity"], launches=measured, rows=assembly["rows"],
                  package_trace="full" if tracing else "off",
                  sim_mxm_threads=int(env.get("FTLPU_SIM_MXM_THREADS", "1")),
                  full_output=complete, row_output_starts=output_starts, dtype=assembly["dtype"],
                  output=str(output), output_sha256=assembly["output_sha256"])
    if tracing:
        record.update(timing=row_timing.combined([e["timing"] for e in measured], units),
                      activity=row_timing.combined_activity(measured),
                      stage_timing=row_timing.stage_timing(measured, units),
                      fixed_work_bounds=row_timing.fixed_work_bounds(measured, units))
    write_json(out/"execution.json", record)
    return record


def runtime_tools(build, package_build, target, full):
    """Use a separate CModel build without copying or replacing any tools."""
    builds = {"compile": build, "package": package_build}
    if full:
        builds["export"] = build
    tools = {k: runner.executable(root, "Release", k) for k, root in builds.items()}
    for file in tools.values():
        proof.checked_file(file)
    # A matched compiler does not certify a second build's physical routes.
    for root in dict.fromkeys(builds.values()):
        required = [key for key, path in builds.items() if path == root and key != "compile"]
        if required:
            args = SimpleNamespace(build_dir=root, config="Release", suite="special", target_config=target)
            issues = runner.check_runtime_target(args, [], required_tools=required)
            require(not issues, " / ".join(issues))
    return tools


def run_row_bundle(bundle, build, target, out, *, output_starts=None, previous=None,
                   package_trace=None, sim_mxm_threads=None, package_build=None):
    bundle, build, target, out = [Path(p).resolve() for p in (bundle, build, target, out)]
    validate_bundle(bundle)
    hardware = read(target)
    require(hardware["sxm"]["transpose_architecture"] == "fifo", "expected FIFO")
    settings = simulation_options(hardware, os.environ, package_trace, sim_mxm_threads)
    full = settings["FTLPU_PACKAGE_TRACE"] == "full"
    require(full or previous is None, "archive reuse requires full traces")
    package_build = Path(package_build).resolve() if package_build is not None else build
    tools = runtime_tools(build, package_build, target, full)
    if previous is not None:
        previous = Path(previous).resolve(strict=True)
        require(previous.is_dir() and out != previous and not out.is_relative_to(previous)
                and not previous.is_relative_to(out), "choose a new directory outside the previous run")
    out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in runner.clean_environment(out).items() if not k.startswith("FTLPU_")}
    env.update(settings)
    return execute(bundle, target, out, tools, env, output_starts, previous)
