"""Check Kernel to Plan operand contracts on a split W8 FFN projection.

Supply an archived or freshly generated MAX FIFO Plan for the same Kernel.
The positive case is replayed last, so a negative case cannot inherit a
successful export. Set --expected-image to verify binary compatibility.
"""
import argparse
from pathlib import Path
import re
import subprocess


def mutations(plan):
    lines = [line for line in plan.splitlines() if '"ftlpu.plan.handoff"' in line]
    invalid = "invalid saved tile operand"
    cases = [
        # Keep legal geometry, but change the exact affine stride.
        ("serial-stride", 'contract = "read_serial_vector_words"',
         "column_stride = 160 : i64", "column_stride = 159 : i64", invalid),
        # The resident LHS must not compete with the direct RHS.
        ("rhs-peer", 'contract = "read_local_sum_rhs"',
         "distinct_from_inputs = [0]", "distinct_from_inputs = []", invalid),
        # A valid address in the other half of the same projection.
        ("pair-offset", 'kind = "fp32_page_sum_pair"',
         "source_column = 0 : i64", "source_column = 640 : i64",
         "stored partial-sum region does not match"),
        # Contradictory metadata used to go unnoticed on ordinary words.
        ("mixed-ownership", 'contract = "read_projection_words"',
         'contract = "read_projection_words"',
         'contract = "read_projection_words", replica_family = 1 : i64', invalid),
    ]
    # External loads have no physical producer or subview.
    cases.append(("external-view", 'reason = "external input region"',
                  "view = {}", 'view = {kind = "element_runs", elements = 1 : i64, runs = array<i64: 0, 0, 1, 1>}',
                  "Plan external region disagrees with its input tensor"))
    header, rest = plan.split("\n", 1)
    for name, original, replacement, error in [
        ("tiling-width", "heads_per_tile = 32 : i64", "heads_per_tile = 32 : i32",
         "invalid Plan tile dimensions"),
        ("wide-count", "ffn_groups = 0 : i64", "ffn_groups = 0 : i128",
         "missing decoder region traits"),
        ("rne-type", "ftlpu.plan.vxm_rne_boundaries,", "ftlpu.plan.vxm_rne_boundaries = false,",
         "resident BF16 rounding changed"),
    ]:
        if header.count(original) != 1:
            raise ValueError(f"Plan does not exercise {name}")
        yield name, header.replace(original, replacement) + "\n" + rest, error
    for name, selector, original, replacement, diagnostic in cases:
        line = next((s for s in lines if selector in s and original in s), None)
        if line is None:
            raise ValueError(f"Plan does not exercise {name}")
        yield name, plan.replace(line, line.replace(original, replacement, 1), 1), diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("compile", "kernel", "target-config", "plan", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--expected-image", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    kernel, count = re.subn(r'ftlpu.artifact_directory = "[^"]+"',
                            f'ftlpu.artifact_directory = "{out.as_posix()}"',
                            args.kernel.read_text(encoding="utf-8"))
    if count != 1:
        raise ValueError("expected one artifact directory")
    (out / "kernel.mlir").write_bytes(kernel.encode())
    command = [str(args.compile.resolve()), "--input-stage", "kernel",
               "--input", "kernel.mlir", "--target-config", str(args.target_config.resolve()),
               "--icu-compression", "raw-macro", "--sxm-architecture", "fifo",
               "--mxm-execution", "ws", "--require-resolved-handoffs",
               "--emit-device-tasks", "--verify-icu-issues", "--device-task-inputs", "inputs.txt",
               "--output", "tasks.json", "--input-plan"]
    plan = args.plan.read_text(encoding="utf-8")
    products = [out / x for x in ("tasks.json", "task0.ftlpu", "model.ftlpum")]
    for name, text, error in [*mutations(plan), ("valid", plan, None)]:
        filename = name + ".mlir"
        (out / filename).write_bytes(text.encode())
        result = subprocess.run([*command, filename], cwd=out, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        log = out / (name + ".log")
        log.write_bytes(result.stdout)
        if error:
            if (result.returncode != 1 or error.encode() not in result.stdout or
                    any(p.exists() for p in products)):
                raise RuntimeError(f"expected rejection without export, see {log}")
        elif result.returncode or not all(p.is_file() for p in products):
            raise RuntimeError(f"valid replay failed, see {log}")
    if args.expected_image and products[1].read_bytes() != args.expected_image.read_bytes():
        raise RuntimeError("task image differs from the reference")


if __name__ == "__main__":
    main()
