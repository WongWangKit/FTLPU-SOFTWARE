"""Exercise both FIFO captures and archived Plan replay through the compiler."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def require(valid, detail):
    if not valid:
        raise RuntimeError(detail)


def check(compiler, config, root):
    rows, keys, dim = 640, 977, 128  # Two query words and a partial key word.
    types = [f"tensor<1x{n}x1x{dim}xbf16>" for n in (rows, keys, keys)]
    operands = []
    for i, count in enumerate((rows, keys, keys)):
        path = root / f"input-{i}.bin"
        path.write_bytes(bytes([i + 1, 62]) * (count * dim))
        operands.append(path.as_posix())
    module = root / "context.mlir"
    module.write_text(f"""module {{
  func.func @forward(%q: {types[0]}, %k: {types[1]}, %v: {types[2]}) -> {types[0]}
      attributes {{ftlpu.logical_inputs = {json.dumps(operands)}, ftlpu.artifact_directory = "{root.as_posix()}"}} {{
    %out = "ftlpu.kernel.flash_attention"(%q, %k, %v)
        {{scale=0.08838834765:f32,causal=false,query_position=0:i64,operand_precision="bf16_qkp"}}
        : ({", ".join(types)}) -> {types[0]}
    return %out : {types[0]}
  }}
}}
""")
    common = [compiler, "--input-stage", "kernel", "--input", module,
              "--target-config", config, "--icu-compression", "raw-macro",
              "--sxm-architecture", "fifo", "--mxm-execution", "ws",
              "--require-resolved-handoffs"]

    def run(directory, *options, message=None):
        proc = subprocess.run([*common, *options], cwd=directory, capture_output=True)
        log = (proc.stdout + proc.stderr).decode("utf-8", "replace")
        if message is None:
            require(proc.returncode == 0, log[-1000:])
        else:
            require(proc.returncode == 1 and message in log and
                    not (directory / "tasks.json").exists(), log[-1000:])

    run(root, "--emit-plan", "--output", "plan.mlir")
    plan = (root / "plan.mlir").read_text()
    paired = "ftlpu.plan.panel_paired_fifo"
    require(plan.count(paired) == 1, "missing or duplicate paired policy")

    def replay(label, text, diagnostic=None):
        directory = root / label
        directory.mkdir()
        (directory / "plan.mlir").write_text(text)
        run(directory, "--input-plan", "plan.mlir", "--emit-device-tasks", "--verify-icu-issues",
            "--device-task-inputs", "inputs.txt", "--output", "tasks.json",
            message=diagnostic)
        if diagnostic:
            return
        tasks = json.loads((directory / "tasks.json").read_bytes())
        graph = json.loads((directory / "graph_plan.json").read_bytes())
        groups = {}
        for node in graph["nodes"]:
            if "shared_fifo_frame" in node:
                require(node["direct_fifo_capture"], node)
                groups.setdefault(node["shared_fifo_frame"], []).append(
                    (node["node"], node["capture_hemisphere"]))
        for base, captures in groups.items():
            require(captures == [(base + 1, "east"), (base + 3, "west")], captures)
        values = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in directory.glob("input*.bin")}
        require(values and tasks, "empty device package")
        streams = [e for e in graph["physical_schedule"]["query_pipeline"]
                   if e["strategy"] == "column_fifo_accumulator"]
        require(streams and all(item["memory_row_step"] == 4 for item in streams), streams)
        return len(groups), sum(t["vxm_commands"] for t in tasks), values

    current, frames, bindings = replay("new", plan)
    previous, old_frames, old_bindings = replay("legacy", plan.replace(paired + ", ", ""))
    require(current > 0 and not previous and frames + current == old_frames,
            (current, previous, frames, old_frames))
    require(bindings == old_bindings, "pairing changed a physical input")
    replay("bad-type", plan.replace(paired, paired + " = false"), "paired FIFO captures require")
    # A paired return may follow an earlier read on the same queue only
    # when every level of the recorded physical policy is still present.
    dependencies = {
        "panel_operand_rows": "paired FIFO captures require",
        "panel_fifo_queues": "panel operand geometry requires independent FIFO queues",
        "panel_banked_columns": "independent FIFO queues require banked columns",
    }
    for attribute, error in dependencies.items():
        spelling = f"ftlpu.plan.{attribute}, "
        require(plan.count(spelling) == 1, attribute)
        replay("missing-" + attribute, plan.replace(spelling, ""), error)
    print("Verified paired FIFO", current, "frames saved,", len(bindings), "unchanged inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.target_config.read_bytes())
    topo = cfg["topology"]
    if (topo["tiles_per_slice"] * topo["lanes_per_tile"] != 320 or
            cfg["sxm"]["transpose_architecture"] != "fifo" or cfg["vxm"]["alus"] != 16 or
            cfg["mem"]["banks_per_slice"] != 2 or cfg["sr"]["registers_per_lane"] != 64 or
            cfg["throughput"]["mxms_per_hemisphere"] != 2 or
            cfg["throughput"]["mxm_weight_buffers"] != 2):
        raise SystemExit(77)
    with tempfile.TemporaryDirectory() as folder:
        check(args.compile.resolve(), args.target_config.resolve(), Path(folder).resolve())
