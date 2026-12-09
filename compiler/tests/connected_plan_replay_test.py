"""Check separate Kernel/Plan processes against one-shot compilation and actual raw-macro execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def executed_queues(directory):
    files = sorted([*directory.glob("*.icu.csv"), *directory.glob("*.imem.bin"), directory / "index.csv"])
    value = hashlib.sha256()
    for path in files:
        value.update(path.name.encode() + b"\0" + bytes.fromhex(digest(path)))
    return {"files": len(files), "sha256": value.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compiler", "runner", "exporter", "target", "kernel", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="Directory with independently checked actual.N.bin outputs")
    parser.add_argument("--alternate-kernel", type=Path, help="Same graph with native channel order requested")
    parser.add_argument("--require-peer-relay", action="store_true", help="Require a tile to use a physical peer relay")
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Retarget only the one-shot artifact directory. Every replay receives
    # this exact Kernel file, including its original tensor bindings.
    kernel = root / "source.kernel.mlir"
    source = args.kernel.read_text(encoding="utf-8")
    value = json.dumps(str(root / "one_shot"))
    source, count = re.subn(r'ftlpu.artifact_directory = "[^"]+"',
                            lambda _: "ftlpu.artifact_directory = " + value, source, count=1)
    assert count == 1
    kernel.write_text(source, encoding="utf-8")
    common = ["--input-stage", "kernel", "--target-config", args.target.resolve(),
              "--mxm-execution", "ws", "--icu-compression", "raw-macro"]
    report = {"kernel_sha256": digest(kernel), "target_sha256": digest(args.target),
              "compiler_sha256": digest(args.compiler), "runner_sha256": digest(args.runner),
              "commands": [], "cases": {}}
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo")

    def run(folder, step, command, success=True):
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / (step + ".log")
        command = list(map(str, command))
        with log.open("wb") as f:
            proc = subprocess.run(command, cwd=folder, env=env, stdout=f, stderr=subprocess.STDOUT)
        report["commands"].append(dict(step=step, arguments=command, exit=proc.returncode, log=str(log)))
        if (proc.returncode == 0) != success:
            raise RuntimeError(f"{step} returned {proc.returncode}; see {log}")

    def plan(source, name):
        folder = root / name
        path = folder / "plan.mlir"
        run(folder, "plan", [args.compiler.resolve(), *common, "--input", source, "--emit-plan", "--output", path])
        assert set(p.name for p in folder.iterdir()) <= {"plan.log", "plan.mlir"}
        return path

    def execute(name, saved=None):
        folder = root / name
        program = folder / "program.ftlpu"
        flags = ["--input-plan", saved] if saved else []
        run(folder, "compile", [args.compiler.resolve(), *common, "--input", kernel, *flags, "--output", program])
        run(folder, "execute", [args.runner.resolve(), program, folder / "inputs.txt", folder / "actual",
                                folder / "runtime.pipeline.csv"])
        run(folder, "export", [args.exporter.resolve(), folder / "actual.runtime.ftlpu", folder / "runtime_icu_programs",
                               "--pre-execution-dir", folder / "actual.pre_execution", "--compute-imem-segments"])
        graph = json.loads((folder / "graph_plan.json").read_bytes())
        bindings = {k: graph[k] for k in ("memory_resource_allocations", "weight_page_placements",
                                          "resident_output_views", "linker_mem_transports")}
        actual = {p.name: digest(p) for p in sorted(folder.glob("actual.*.bin"))}
        assert actual and (folder / "runtime_icu_programs/index.csv").is_file()
        if args.reference:
            assert actual == {p.name: digest(p) for p in args.reference.glob("actual.*.bin")}
        data = dict(program=digest(program), image=digest(folder / "actual.runtime.ftlpu"),
                    physical_bindings=hashlib.sha256(json.dumps(bindings, sort_keys=True).encode()).hexdigest(),
                    pipeline=digest(folder / "runtime.pipeline.csv"), outputs=actual,
                    executed_queues=executed_queues(folder / "runtime_icu_programs"),
                    packed_inputs=[digest(Path(p)) for p in (folder / "inputs.txt").read_text().splitlines()],
                    staging_domains=len(graph["linker_mem_transports"]))
        report["cases"][name] = data
        return data

    saved = plan(kernel, "symbolic")
    exported_hash = digest(saved)
    standard = execute("one_shot")
    replay = execute("from_plan", saved)
    assert exported_hash == digest(saved) == digest(root / "one_shot/plan.mlir")
    assert standard == replay, [k for k in standard if standard[k] != replay[k]]
    # A third process must schedule exactly the placements saved by the second.
    # Use the same directory for both schedules so input filename attributes match.
    opt = args.compiler.resolve().with_name("ftlpu_opt" + args.compiler.suffix)
    stage = root / "from_tensor"
    tensor = stage / "physical.tensor.mlir"
    opt_flags = ["--target-config", args.target.resolve(), "--mxm-execution", "ws", "--icu-compression", "raw-macro"]
    run(stage, "allocate", [opt, "--pipeline", "ftlpu-plan-to-tensor", "--input", saved,
                            "--kernel-input", kernel, "--output", tensor, *opt_flags])
    placed = tensor.read_text(encoding="utf-8")
    assert '"ftlpu.tensor.bound_tile"' in placed
    assert not re.search(r'ftlpu[.](?:schedule|stream|command)[.]', placed), "Tensor stage already contains FU scheduling"
    run(stage, "schedule", [opt, "--pipeline", "ftlpu-tensor-to-schedule", "--input", tensor,
                            "--output", stage / "schedule.mlir", *opt_flags])
    # The schedule in this process comes entirely from the physical Tensor file.
    # Check the executable too: identical MEM bindings alone would miss a change
    # in FU operations, ICU ordering or the selected weight load mode.
    staged_program = stage / "from_tensor.ftlpu"
    run(stage, "assemble", [args.compiler.resolve(), "--input-stage", "schedule", "--input",
                            stage / "schedule.mlir", "--output", staged_program, *opt_flags])
    assert digest(staged_program) == replay["program"], "physical Tensor replay changed raw instructions"
    report["from_tensor_program_sha256"] = digest(staged_program)
    # A public view must retain both the physical readout and the decision to
    # gather. Changing just the latter would export a different tensor.
    changed, count = re.subn(r"(requires_gather = )(true|false)",
                             lambda m: m[1] + ("false" if m[2] == "true" else "true"),
                             placed, count=1)
    assert count
    bad_export = stage / "wrong_export.tensor.mlir"
    bad_export.write_text(changed, encoding="utf-8")
    run(stage, "reject_export", [opt, "--pipeline", "ftlpu-tensor-to-schedule", "--input", bad_export,
        "--output", stage / "wrong_export.schedule.mlir", *opt_flags], success=False)
    assert "physical Tensor output disagrees" in (stage / "reject_export.log").read_text(errors="replace")
    graph = json.loads((stage / "graph_plan.json").read_bytes())
    relays = [row for row in graph["transport_buffer_allocations"] if row["binding"] == "physical_tensor"]
    report["peer_relays_used"] = relays
    if args.require_peer_relay:
        assert relays, "fixture must execute at least one transfer through a bound peer relay"
        edges = [line for line in saved.read_text(encoding="utf-8").splitlines()
                 if line.startswith('  "ftlpu.plan.handoff"')]
        assert all('kind = "existing_lowering"' not in line for line in edges)
        assert any('"gather_striped_conv_channels"' in line for line in edges)
        assert any('"gather_bilateral_reduction_rows"' in line for line in edges)
    if relays:
        # These fields belong only to bound scratch capacity ranges. Corrupt
        # them without changing any tensor result, operand or saved Plan.
        invalid_geometry, count = re.subn(r"rows_through = \d+ : i64", "rows_through = 0 : i64", placed)
        assert count
        wrong = stage / "wrong_relay.tensor.mlir"
        wrong.write_text(invalid_geometry, encoding="utf-8")
        run(stage, "reject_relay", [opt, "--pipeline", "ftlpu-tensor-to-schedule", "--input", wrong,
                                    "--output", stage / "wrong_relay.schedule.mlir", *opt_flags], success=False)
        assert "invalid bound peer relay geometry" in (stage / "reject_relay.log").read_text(errors="replace")
    bindings = {k: graph[k] for k in ("memory_resource_allocations", "weight_page_placements",
                                      "resident_output_views", "linker_mem_transports")}
    assert hashlib.sha256(json.dumps(bindings, sort_keys=True).encode()).hexdigest() == replay["physical_bindings"]
    if "native_partitioned_planar_words" in placed:
        bad_rows, count = re.subn(r"partition_storage_rows = 32 : i64",
                                  "partition_storage_rows = 31 : i64", placed)
        assert count, "partitioned normalization must publish its physical row map"
        broken_rows = stage / "wrong_partition.tensor.mlir"
        broken_rows.write_text(bad_rows, encoding="utf-8")
        run(stage, "reject_partition", [opt, "--pipeline", "ftlpu-tensor-to-schedule",
            "--input", broken_rows, "--output", stage / "wrong_partition.schedule.mlir",
            *opt_flags], success=False)
        assert "partitioned normalization requires a physical row" in (stage / "reject_partition.log").read_text(errors="replace")
    pos = placed.index("output_ports = ")
    bad, n = re.subn(r"base_row = (\d+)", lambda m: "base_row = " + str(1 + int(m[1])),
                     placed[pos:], count=1)
    assert n == 1
    invalid = stage / "wrong_port.tensor.mlir"
    invalid.write_text(placed[:pos] + bad, encoding="utf-8")
    run(stage, "reject_port", [opt, "--pipeline", "ftlpu-tensor-to-schedule", "--input", invalid,
                               "--output", stage / "invalid.schedule.mlir", *opt_flags], success=False)
    assert "physical Tensor port or dependency mismatch" in (stage / "reject_port.log").read_text(errors="replace")
    # Change only the allocation record. The tile ports and lifetimes stay
    # valid, so a scheduler that searches for a fresh row would hide this.
    assert "ftlpu.bound_output_allocations =" in placed
    changed, count = re.subn(r"(ftlpu\.bound_output_allocations = \[\{[^}]*?base_row = )\d+",
                             r"\g<1>-1", placed, count=1)
    assert count == 1, "connected replay fixture must exercise a bound output row"
    bad_home = stage / "wrong_output_row.tensor.mlir"
    bad_home.write_text(changed, encoding="utf-8")
    run(stage, "reject_output_row", [opt, "--pipeline", "ftlpu-tensor-to-schedule",
        "--input", bad_home, "--output", stage / "wrong_row.schedule.mlir", *opt_flags], success=False)
    assert "invalid bound Tensor output allocation" in (stage / "reject_output_row.log").read_text(errors="replace")
    if args.alternate_kernel:
        alternative = plan(args.alternate_kernel.resolve(), "alternative")
        assert digest(alternative) != exported_hash
        control = execute("from_alternative", alternative)
        assert control["outputs"] == replay["outputs"]
        assert control["program"] != replay["program"] and control["physical_bindings"] != replay["physical_bindings"]
        assert control["staging_domains"] > replay["staging_domains"]
    malformed = root / "missing_tile_reader.mlir"
    lines = saved.read_text(encoding="utf-8").splitlines(keepends=True)
    if args.require_peer_relay:
        # This shape feeds Conv1D through a peer relay. Its downstream L2
        # reader can differ from the large, directly handed-off fixture.
        consumer = json.dumps(relays[0]["phase"])
        idx = next(i for i, line in enumerate(lines) if line.startswith('  "ftlpu.plan.handoff"')
                   and f"consumer = {consumer}" in line and "input = 0 :" in line)
    else:
        idx = next(i for i, line in enumerate(lines) if '"local_sxm_word_input"' in line)
    malformed.write_text("".join(lines[:idx] + lines[idx+1:]), encoding="utf-8")
    rejected = root / "rejected"
    run(rejected, "missing_tile_reader", [args.compiler.resolve(), *common, "--input", kernel, "--input-plan",
        malformed, "--output", rejected / "program.ftlpu"], success=False)
    assert not (rejected / "program.ftlpu").exists()
    ir = saved.read_text(encoding="utf-8")
    for name, before, after, diagnostic in [
        ("missing_order", "ftlpu.plan.tile_order =", "ftlpu.plan.omitted_order =", "incomplete saved tile order"),
        ("wrong_native_tile", 'ftlpu.plan.tile = "', 'ftlpu.plan.tile = "wrong_', "out of order"),
    ]:
        assert before in ir
        damaged = root / (name + ".mlir")
        damaged.write_text(ir.replace(before, after, 1), encoding="utf-8")
        run(rejected, name, [args.compiler.resolve(), *common, "--input", kernel, "--input-plan",
                             damaged, "--output", rejected / "program.ftlpu"], success=False)
        assert diagnostic in (rejected / (name + ".log")).read_text(errors="replace")
    # The Plan must specify where a packed C2C ingress lands even if an
    # affine reader also constrains the result buffer.
    lines = ir.splitlines(keepends=True)
    ingress = next((i for i, line in enumerate(lines) if line.startswith('  "ftlpu.plan.handoff"')
                    and 'kind = "external_load"' in line and 'c2c_ingress =' in line), None)
    if ingress is not None:
        damaged_lines = lines.copy()
        damaged_lines[ingress], n = re.subn(r'c2c_ingress = \{[^}]+\}(?:, )?', '', lines[ingress], count=1)
        assert n == 1
        missing = root / "missing_ingress_port.mlir"
        missing.write_text("".join(damaged_lines), encoding="utf-8")
        run(rejected, "missing_ingress_port", [opt, "--pipeline", "ftlpu-plan-to-tensor",
            "--input", missing, "--kernel-input", kernel, "--output", rejected / "invalid.tensor.mlir",
            *opt_flags], success=False)
        assert "invalid saved C2C input port" in (rejected / "missing_ingress_port.log").read_text(errors="replace")
    if "writer_constrained" in ir:
        damaged = root / "missing_writer.mlir"
        damaged.write_text(ir.replace("writer_constrained", "omitted_writer", 1), encoding="utf-8")
        run(rejected, "missing_writer", [args.compiler.resolve(), *common, "--input", kernel,
            "--input-plan", damaged, "--output", rejected / "program.ftlpu"], success=False)
        assert "fixed writer contract" in (rejected / "missing_writer.log").read_text(errors="replace")
    target_mismatch = root / "other_word_width.mlir"
    incompatible, count = re.subn(r'ftlpu\.plan\.word_lanes = 32 : i64', 'ftlpu.plan.word_lanes = 16 : i64',
                                  saved.read_text(encoding="utf-8"), count=1)
    assert count == 1
    target_mismatch.write_text(incompatible, encoding="utf-8")
    run(rejected, "target_mismatch", [args.compiler.resolve(), *common, "--input", kernel, "--input-plan",
        target_mismatch, "--output", rejected / "program.ftlpu"], success=False)
    assert "requires replanning" in (rejected / "target_mismatch.log").read_text(encoding="utf-8", errors="replace")
    assert not (rejected / "program.ftlpu").exists()
    report["status"] = "passed"
    (root / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
