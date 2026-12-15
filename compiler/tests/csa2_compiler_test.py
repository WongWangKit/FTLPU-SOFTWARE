import argparse
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = HERE / "Inputs/csa2_indexer_top512.stablehlo.mlir"
GOLDEN = ROOT / "results/csa2_top512/radix_fused_roundtrip_validation.json"


def run(*command):
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{command} failed:\n{result.stdout}\n{result.stderr}")
    return result.stdout


def check_plan_replay(args, kernel, executable, connected=False):
    plan = kernel.with_suffix(".plan.mlir")
    tensor = kernel.with_suffix(".tensor.mlir")
    single = kernel.with_suffix(".one.tensor.mlir")
    image = kernel.with_suffix(".replay.bin")
    strict = "--require-resolved-handoffs"
    run(args.opt, "--pipeline", "ftlpu-kernel-to-plan", "--input", kernel, "--output", plan, strict)
    run(args.opt, "--pipeline", "ftlpu-verify-plan", "--input", plan, "--kernel-input", kernel,
        "--output", kernel.with_suffix(".verified.mlir"), strict)
    def bind(selected):
        return [args.opt, "--pipeline", "ftlpu-plan-to-tensor", "--input", selected,
                "--kernel-input", kernel, "--output", tensor, strict]
    run(*bind(plan))
    run(args.opt, "--pipeline", "ftlpu-kernel-to-tensor", "--input", kernel, "--output", single)
    if single.read_bytes().rstrip(b"\r\n") != tensor.read_bytes().rstrip(b"\r\n") or "physical_ports" not in tensor.read_text():
        raise RuntimeError("CSA2 replay changed the physical Tensor tasks")
    symbolic = plan.read_text()
    if "base_row" in symbolic or "physical_ports" in symbolic:
        raise RuntimeError("CSA2 Plan contains physical placements")
    run(args.compile, "--input-stage", "kernel", "--input", kernel, "--input-plan", plan,
        "--output", image, strict)
    if image.read_bytes() != executable.read_bytes():
        raise RuntimeError("CSA2 replay changed the executable instruction image")
    if connected:
        if 'kind = "direct_read"' not in symbolic or "fp32_quad_planar" not in symbolic:
            raise RuntimeError("missing direct Indexer score handoff")
        changed = kernel.with_suffix(".modified.plan.mlir")
        changed.write_text(symbolic.replace('kind = "direct_read"', 'kind = "copy"'))
        bad = subprocess.run(bind(changed), text=True, capture_output=True)
        if not bad.returncode or "wrong native Plan operand" not in bad.stderr:
            raise RuntimeError("invalid radix score handoff passed replay: " + bad.stderr)
        changed.write_text(symbolic.replace("pack_limit = 64", "pack_limit = 16"))
        alternative = kernel.with_suffix(".alternative.bin")
        run(args.compile, "--input-stage", "kernel", "--input", kernel, "--input-plan", changed,
            "--output", alternative, strict)
        with alternative.open("rb") as stream:
            if stream.readline().split()[-1] != b"16":
                raise RuntimeError("radix backend ignored the saved packing threshold")
    return image


def check_standalone(args, expected):
    n = args.candidates
    score_type = f"tensor<{n}xf32>"
    keys_type = f"tensor<{n}x128xbf16>"
    score = f"""
module {{
  func.func @score(%query: tensor<32x128xbf16>, %keys: {keys_type},
                   %weights: tensor<32xf32>) -> {score_type} {{
    %scores = ftlpu.kernel.indexer_score %query, %keys, %weights
      : (tensor<32x128xbf16>, {keys_type}, tensor<32xf32>) -> {score_type}
    return %scores : {score_type}
  }}
}}
"""
    select = f"""
module {{
  func.func @select(%scores: {score_type}) -> tensor<512xi32> {{
    %indices = ftlpu.kernel.top512_indices %scores
      : ({score_type}) -> tensor<512xi32>
    return %indices : tensor<512xi32>
  }}
}}
"""
    for name, source in (("score", score), ("select", select)):
        kernel = args.output / f"{name}.kernel.mlir"
        executable = args.output / f"{name}.plan"
        kernel.write_text(source)
        run(args.compile, "--input", kernel, "--input-stage", "kernel",
            "--output", executable)
        executable = check_plan_replay(args, kernel, executable)
        if name == "select":
            alias = args.output / "select.wide.plan"
            run(args.compile, "--input", kernel, "--input-stage", "kernel",
                "--sxm-architecture", "wide", "--output", alias)
            if alias.read_bytes() != executable.read_bytes():
                raise RuntimeError("wide alias did not select the configured FIFO SXM")
        result = json.loads(run(args.runner, "--compiled", executable))
        if name == "score":
            if result["verified_scores"] != n or not result["compiled_indexer_tiles"]:
                raise RuntimeError("standalone Indexer result differs from CPU scores")
        elif result["indices"] != expected or not result["compiled_radix_fragments"]:
            raise RuntimeError("standalone Top-512 differs from the connected kernels")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", type=Path, required=True)
    parser.add_argument("--compile", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=16384)
    parser.add_argument("--check-standalone", action="store_true")
    parser.add_argument("--radix-trace-dir", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frontend = args.output / "csa2.stablehlo.mlir"
    kernel = args.output / "csa2.kernel.mlir"
    executable = args.output / "csa2.plan"
    frontend.write_text(FIXTURE.read_text().replace("16384", str(args.candidates)))
    run(args.opt, "--input", frontend, "--output", kernel,
        "--pipeline", "ftlpu-stablehlo-to-kernel")
    ir = kernel.read_text()
    if (ir.count("ftlpu.kernel.indexer_score") != 1 or
            ir.count("ftlpu.kernel.top512_indices") != 1 or "stablehlo." in ir):
        raise RuntimeError(f"CSA2 recognition did not produce two connected kernels:\n{ir}")

    run(args.compile, "--input", frontend, "--output", executable)
    executable = check_plan_replay(args, kernel, executable, connected=True)
    trace = ["--radix-trace-dir", args.radix_trace_dir] if args.radix_trace_dir else []
    result = json.loads(run(args.runner, "--compiled", executable, *trace))
    if (result["verified_scores"] != args.candidates or result["verified_indices"] != 512 or
            len(result["indices"]) != 512 or not result["compiled_indexer_tiles"] or
            not result["compiled_radix_fragments"]):
        raise RuntimeError("CModel did not verify the compiled score tiles and 512 indices")
    if args.candidates == 16384:
        baseline = json.loads(GOLDEN.read_text())["result"]
        if result["indices"] != baseline["indices"] or result["round_choices"] != baseline["round_choices"]:
            raise RuntimeError("compiled indices or intermediate radix choices differ from the CModel fixture")
        if result["timed_radix"]["elapsed_cycles"] > baseline["timed_radix"]["elapsed_cycles"]:
            raise RuntimeError("compiled radix selection exceeded the baseline device cycles")
    if args.check_standalone:
        check_standalone(args, result["indices"])
    (args.output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {result['verified_scores']} scores and 512 indices on the compiled CSA2 plan")


if __name__ == "__main__":
    main()
