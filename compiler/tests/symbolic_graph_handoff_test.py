"""Export an address-free plan from a graph and exercise the registered MLIR verifier."""
import argparse
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def verify(build, graph, target, plan):
    plan.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".exe" if os.name == "nt" else ""
    compiler = build / "compiler" / ("ftlpu-graph-compile" + suffix)
    opt = build / "compiler" / ("ftlpu_opt" + suffix)
    with TemporaryDirectory(dir=plan.parent) as scratch:
        directory = Path(scratch)
        first = directory / "plan.mlir"
        subprocess.run([compiler, "--emit-plan",
                        "--input", graph, "--target-config", target, "--output", first], check=True)
        if set(directory.iterdir()) != {first}:
            raise AssertionError("standalone planning produced physical lowering artifacts")
        check = [opt, "--pipeline", "ftlpu-verify-plan", "--target-config", target,
                 "--output", directory / "verified.mlir", "--input"]
        subprocess.run([*check, first], check=True)
        text = first.read_text(encoding="utf-8")
        if '"ftlpu.plan.buffer"' not in text or 'kind = "public_output"' not in text:
            raise AssertionError("missing symbolic buffers or public result uses")
        invalid, count = re.subn(r'ports = \{', 'ports = {bank = 0 : i64, ', text, count=1)
        invalid = invalid.replace('bank = 0 : i64, }', 'bank = 0 : i64}')
        if not count:
            raise AssertionError("missing symbolic port contract")
        bad = directory / "physical_address.mlir"
        bad.write_text(invalid, encoding="utf-8")
        rejected = subprocess.run([*check, bad], capture_output=True)
        if not rejected.returncode or b"contains a concrete MEM placement" not in rejected.stderr:
            raise AssertionError("a concrete MEM bank must be rejected by the dialect verifier")
        invalid, count = re.subn(r'(kind = "affine_word_view", offset = )-?\d+',
                                 r'\g<1>9223372036854775807', text, count=1)
        if count:
            bad.write_text(invalid, encoding="utf-8")
            rejected = subprocess.run([*check, bad], capture_output=True)
            if not rejected.returncode or b"affine read exceeds its symbolic buffer" not in rejected.stderr:
                raise AssertionError("an out-of-range relative view must be rejected before allocation")
        plan.write_bytes(first.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("build", "graph", "target", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    verify(args.build.resolve(), args.graph.resolve(), args.target.resolve(), args.out.resolve())
