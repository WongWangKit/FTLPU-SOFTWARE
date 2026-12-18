"""Exercise native 320-square products and diagnose unsupported integer dots."""

import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def compile_input(source, output):
        return subprocess.run([args.tool, "--input", source, "--output", output,
                               "--verify-icu-issues"], capture_output=True, text=True)

    result = compile_input(args.input, args.output)
    assert result.returncode != 0 and "NMX2 does not support INT8 activations" in result.stderr, result
    original = args.input.read_text(encoding="utf-8")
    for weight in ("bf16", "i8"):
        source = args.output.with_suffix(f".{weight}.mlir")
        output = source.with_suffix(".ftlpu")
        # Preserve the original dimensions and operand order.
        product = original.replace("xi32>", "xbf16>")
        product = product.replace("%arg0: tensor<320x320xi8>", "%arg0: tensor<320x320xbf16>")
        product = product.replace("(tensor<320x320xi8>", "(tensor<320x320xbf16>")
        product = product.replace("xi8>", f"x{weight}>")
        source.write_text(product, encoding="utf-8")
        result = compile_input(source, output)
        assert result.returncode == 0, result.stderr
        assert b"NMX2" in output.read_bytes()
        plan = json.loads(Path(str(output) + ".resource_plan.json").read_text())
        assert plan["strategy"] == "native_compute" and plan["max_cycle"] > 0, plan


if __name__ == "__main__":
    main()
