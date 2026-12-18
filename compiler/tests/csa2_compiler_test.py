import argparse
import json
import re
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = HERE / "Inputs/csa2_indexer_top512.kernel.mlir"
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


def check_indexer_pages(args, kernel, executable):
    # Use an actual smaller legal page. The last tile must be short and
    # decoding must consume the stored page width, not the old ABI maximum.
    saved = kernel.with_suffix(".plan.mlir").read_text()
    header, payload = executable.read_bytes().split(b"\n", 1)
    fields = header.split()
    if len(fields) != 7 or fields[0] != b"FTLPU-CSA2-2":
        raise RuntimeError("missing CSA2 Indexer page width")
    width = int(fields[4])
    groups = args.candidates // 32
    narrow = min(5, width - 1)
    if narrow < 1:
        raise RuntimeError("expected a multi-group Indexer page")
    changed = kernel.with_suffix(".width.plan.mlir")
    image = kernel.with_suffix(".width.bin")
    command = [args.compile, "--input-stage", "kernel", "--input", kernel,
               "--input-plan", changed, "--output", image]
    if "weight_buffers = 2 " not in saved:
        raise RuntimeError("missing Indexer double buffering choice")
    changed.write_text(saved.replace("weight_buffers = 2 ", "weight_buffers = 3 "))
    bad = subprocess.run(command, capture_output=True, text=True)
    if not bad.returncode or "weight_buffers" not in bad.stderr:
        raise RuntimeError("invalid Indexer buffer count was not rejected")
    # Isolate the NMX2 buffering decision from the page-width choice.
    # The fixed-size ABI header must be unchanged, the program must differ.
    changed.write_text(saved.replace("weight_buffers = 2 ", "weight_buffers = 1 "))
    run(*command)
    one_header, one_payload = image.read_bytes().split(b"\n", 1)
    if one_header != header or one_payload == payload:
        raise RuntimeError("standalone Indexer ignored single buffering or changed the page width")
    single = json.loads(run(args.runner, "--compiled", image))
    if (single["verified_scores"] != args.candidates
            or single["compiled_indexer_tiles"] != (groups + width - 1) // width):
        raise RuntimeError("single-buffered Indexer failed to replay")
    for step in (0, 33, narrow):
        text, count = re.subn(r"groups_per_page = \d+", f"groups_per_page = {step}", saved)
        if count != 1:
            raise RuntimeError("missing Indexer group count")
        changed.write_text(text)
        if step != narrow:
            bad = subprocess.run(command, capture_output=True, text=True)
            if not bad.returncode or "groups_per_page" not in bad.stderr:
                raise RuntimeError("illegal CSA2 group count accepted or unrelated error: " + bad.stderr)
            continue
        run(*command)
        with image.open("rb") as stream:
            if int(stream.readline().split()[4]) != step:
                raise RuntimeError("backend discarded Indexer page selection")
        result = json.loads(run(args.runner, "--compiled", image))
        if (result["compiled_indexer_tiles"] != (groups + step - 1) // step
                or result["verified_scores"] != args.candidates):
            raise RuntimeError("runtime did not use the saved Indexer page selection")

    # Version 1 had the mandatory maximum width and no page-width field.
    legacy = kernel.with_suffix(".legacy.bin")
    legacy.write_bytes(b" ".join([b"FTLPU-CSA2-1", *fields[1:4], *fields[5:]]) + b"\n" + payload)
    if json.loads(run(args.runner, "--compiled", legacy))["verified_scores"] != args.candidates:
        raise RuntimeError("failed to decode legacy CSA2 program")
    for invalid in (b"0", b"99999"):
        malformed = kernel.with_suffix(".invalid.bin")
        malformed.write_bytes(b" ".join([*fields[:4], invalid, *fields[5:]]) + b"\n" + payload)
        bad = subprocess.run([args.runner, "--compiled", malformed], text=True, capture_output=True)
        if not bad.returncode or "page width" not in bad.stderr:
            raise RuntimeError("invalid CSA2 executable width was not rejected")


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
            check_indexer_pages(args, kernel, executable)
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
    frontend = args.output / "csa2.kernel.mlir"
    kernel = args.output / "csa2.kernel.mlir"
    executable = args.output / "csa2.plan"
    frontend.write_text(FIXTURE.read_text().replace("16384", str(args.candidates)))
    run(args.opt, "--input", frontend, "--output", kernel,
        "--pipeline", "ftlpu-verify-kernel")
    ir = kernel.read_text()
    if (ir.count("ftlpu.kernel.indexer_score") != 1 or
            ir.count("ftlpu.kernel.top512_indices") != 1 or ".dot_general" in ir or ".sort" in ir):
        raise RuntimeError(f"CSA2 recognition did not produce two connected kernels:\n{ir}")

    run(args.compile, "--input", frontend, "--output", executable)
    executable = check_plan_replay(args, kernel, executable, connected=True)
    trace = ["--radix-trace-dir", args.radix_trace_dir] if args.radix_trace_dir else []
    result = json.loads(run(args.runner, "--compiled", executable, *trace))
    if (result["verified_scores"] != args.candidates or result["verified_indices"] != 512 or
            len(result["indices"]) != 512 or not result["compiled_indexer_tiles"] or
            not result["compiled_radix_fragments"]):
        raise RuntimeError("CModel did not verify the compiled score tiles and 512 indices")
    if not result["mxm_iw_compute_overlap_cycles"]:
        raise RuntimeError("no overlapped MXM load and compute on multi-panel Indexer")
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
