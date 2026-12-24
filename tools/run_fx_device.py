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


def run_device(module, inputs, *, build, target, out, state=None, attention_precision=None):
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

    def run(name, *options, log_name=None):
        cmd = [str(tools[name]), *map(str, options)]
        result = subprocess.run(cmd, env=env, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out/f"{log_name or name}.log").write_bytes(result.stdout)
        if result.returncode:
            raise RuntimeError(f"{name} failed: {result.stdout[-1500:].decode(errors='replace')}")
        return result.stdout.decode(errors="replace")

    binary = out/"program.ftlpu"
    run("compile", "--input", source, "--input-stage", "kernel", "--output", binary,
        "--target-config", target, "--icu-compression", "raw-macro", "--verify-icu-issues")
    trace = out/"runtime.pipeline.csv"
    log = run("stage", binary, listing, out/"actual", trace, log_name="compiled_stage_file_runner")
    proof.require(f"sxm_architecture={arch}" in log.split(), "runtime target mismatch")
    proof.require("host_operations=0" in log.split(), "missing device-only execution evidence")
    executed = proof.checked_file(out/"actual.runtime.ftlpu")
    plan = json.loads((out / "program.ftlpu.resource_plan.json").read_bytes())
    blocks = plan["native_blocks"]
    stats = dict(word.split("=", 1) for word in log.split() if "=" in word)
    proof.require(int(stats["execution_epochs"]) == (blocks or 1), "incomplete device launches")
    proof.require(int(stats["weight_page_prefetches"]) == blocks, "incomplete weight uploads")
    proof.trace(trace)
    export_programs(run, out, executed, blocks, config["target"]["name"])
    outputs = [proof.checked_file(out/f"actual.{i}.bin") for i in range(len(abi["outputs"]))]
    artifacts = [out/"capture.pt2", out/"capture_signature.json", source, out/"bindings.json", binary, executed, trace, *outputs]
    runner.write_json(out/"execution.json", dict(
        source="torch.export", native_blocks=blocks, target=runner.digest(target),
        tools={k:runner.digest(v) for k,v in tools.items()},
        inputs=[runner.digest(Path(f)) for f in files],
        artifacts={p.name:runner.digest(p) for p in artifacts}))
    return outputs
