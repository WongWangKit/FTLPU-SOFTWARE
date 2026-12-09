"""Replay a saved Plan in a fresh compiler and compare it with a one-shot Kernel build."""
import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay(build, graph, target, out, check_rotary, check_alternative):
    one = out / "one_shot"
    split = out / "from_plan"
    planning = out / "symbolic"
    for directory in (one, split, planning):
        directory.mkdir(parents=True, exist_ok=True)
    suffix = ".exe" if os.name == "nt" else ""
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    commands = []

    def invoke(name, tool, directory, args, expected_error=None):
        command = [str(build / "compiler" / (tool + suffix)), *map(str, args)]
        commands.append(dict(cwd=str(directory), argv=command))
        (out / "run_commands.json").write_text(json.dumps(commands, indent=2))
        log = directory / (name + ".log")
        with log.open("wb") as stream:
            result = subprocess.run(command, cwd=directory, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if expected_error is None:
            if result.returncode:
                raise RuntimeError(f"{name} failed; see {log}")
        elif not result.returncode or expected_error not in log.read_bytes():
            raise AssertionError(f"{name} did not reject the intended constraint; see {log}")

    kernel = one / "kernel.mlir"
    plan = planning / "plan.mlir"
    invoke("import", "ftlpu-graph-compile", one,
           ["--input", graph, "--emit-kernel", "--output", kernel])
    flags = ["--input-stage", "kernel", "--input", kernel, "--target-config", target,
             "--sxm-architecture", "fifo", "--icu-compression", "raw-macro"]
    invoke("one_shot", "ftlpu-compile", one, [*flags, "--output", one / "test.ftlpu"])
    invoke("kernel_to_plan", "ftlpu-compile", planning, [*flags, "--emit-plan", "--output", plan])
    if any((planning / f).exists() for f in ("graph_plan.json", "inputs.txt", "decoder_layer.schedule.mlir", "test.ftlpu")):
        raise AssertionError("Kernel to Plan selected physical bindings")
    plan_hash = digest(plan)
    if plan_hash != digest(one / "plan.mlir"):
        raise AssertionError("one-shot and standalone plans differ")
    invoke("plan_to_tensor", "ftlpu-compile", split, [*flags, "--input-plan", plan, "--output", split / "test.ftlpu"])
    if digest(plan) != plan_hash:
        raise AssertionError("placement modified the selected Plan")
    def inputs(directory):
        return [digest(Path(p)) for p in (directory / "inputs.txt").read_text().splitlines()]
    bindings = json.loads((one / "graph_plan.json").read_bytes())
    if json.loads((split / "graph_plan.json").read_bytes()) != bindings:
        raise AssertionError("one-shot and replayed physical bindings or schedule differ")
    if digest(one / "test.ftlpu") != digest(split / "test.ftlpu") or inputs(one) != inputs(split):
        raise AssertionError("raw programs or ordered physical inputs differ")
    checks = []
    if check_alternative:
        alternate = out / "single_side"
        alternate.mkdir(exist_ok=True)
        lines = plan.read_text(encoding="utf8").splitlines(keepends=True)
        fill = next(i for i, line in enumerate(lines) if 'kind = "copy"' in line and "copy_once_after_producer" in line)
        source = re.search(r'"ftlpu.plan.handoff"\((%\d+)\)', lines[fill])[1]
        owner = next(i for i, line in enumerate(lines) if line.lstrip().startswith(source + ' = "ftlpu.plan.buffer"'))
        producer = re.search(r'producer = "([^"]+)"', lines[owner])[1]
        if 'hemisphere = "both"' not in lines[owner]:
            raise AssertionError("peer fill lacks a mirrored producer")
        lines[owner] = lines[owner].replace('hemisphere = "both"', 'hemisphere = "allocator_selected"')
        del lines[fill]
        chosen = alternate / "selected.mlir"
        chosen.write_text("".join(lines), encoding="utf8")
        invoke("place_single_side", "ftlpu-compile", alternate, [*flags, "--input-plan", chosen,
               "--output", alternate / "test.ftlpu"])
        new_bindings = json.loads((alternate / "graph_plan.json").read_bytes())
        def selected(graph_plan):
            return {edge["requested"] for edge in graph_plan["planar_handoffs"] if edge["producer"] == producer}
        if (selected(bindings) != {"shared_peer"} or selected(new_bindings) != {"native_planar_read"} or
                digest(alternate / "test.ftlpu") == digest(split / "test.ftlpu")):
            raise AssertionError("placement ignored the legal single-side Plan choice")
        checks.append("legal single-side alternative changed physical handoffs and raw program at " + producer)
    if check_rotary:
        # Swap two half-word groups. The resulting domain remains in bounds
        # and passes the generic Plan verifier but no longer implements Kernel.
        text = plan.read_text(encoding="utf8")
        lines = text.splitlines(keepends=True)
        for index, line in enumerate(lines):
            if ('kind = "affine_word_view"' not in line or '.sin_product"' not in line
                    or 'input = 0 : i64' not in line):
                continue
            pattern = r'group_stride = -(\d+) : i64, kind = "affine_word_view", offset = (\d+) : i64'
            match = re.search(pattern, line)
            if match and match[1] == match[2]:
                lines[index] = re.sub(pattern, 'group_stride = '+match[1]+
                                      ' : i64, kind = "affine_word_view", offset = 0 : i64',line)
                break
        else:
            raise AssertionError("no half-rotation read was found")
        rejected = out / "rejected"
        rejected.mkdir(exist_ok=True)
        wrong = rejected / "wrong_half.mlir"
        wrong.write_text("".join(lines), encoding="utf8")
        invoke("in_bounds", "ftlpu_opt", rejected, ["--input", wrong, "--target-config", target,
               "--pipeline", "ftlpu-verify-plan", "--output", rejected / "in_bounds.mlir"])
        invoke("reject_wrong_half", "ftlpu-compile", rejected, [*flags, "--input-plan", wrong,
               "--output", rejected / "test.ftlpu"], b"changes the Kernel word mapping")
        checks.append("in-bounds wrong RoPE half rejected against Kernel")
    report = dict(status="passed", kernel_sha256=digest(kernel), plan_sha256=plan_hash,
                  raw_program_sha256=digest(split / "test.ftlpu"), physical_inputs_sha256=inputs(split),
                  target_sha256=digest(target), physical_graph_equal=True, checks=checks)
    (out / "replay.json").write_text(json.dumps(report, indent=2))
    print("Plan replay matched physical bindings, raw program and ordered physical inputs", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("build", "graph", "target", "out"):
        cli.add_argument("--" + opt, type=Path, required=True)
    cli.add_argument("--check-rotary", action="store_true")
    cli.add_argument("--check-alternative", action="store_true")
    args = cli.parse_args()
    replay(args.build.resolve(), args.graph.resolve(), args.target.resolve(), args.out.resolve(),
           args.check_rotary, args.check_alternative)
