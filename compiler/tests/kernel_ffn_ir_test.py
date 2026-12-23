"""Check W8A16 FFN placements, task graph and native ICU image round trip."""

import argparse
import json
import re
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--compile", type=Path, required=True)
    parser.add_argument("--mode", choices=("resident", "paged"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paged = args.mode == "paged"
    hidden, intermediate = (576, 1536) if paged else (64, 128)
    for stage in ("tensor", "stream"):
        out = args.output_dir / f"ffn.{stage}.mlir"
        subprocess.run([args.tool, "--input", args.input, "--output", out,
                        "--pipeline", f"ftlpu-kernel-to-{stage}", "--icu-compression", "raw-macro"], check=True)
        ir = out.read_text(encoding="utf-8")
        if stage == "tensor":
            for op, count in (("matmul_task", 3), ("swish_task", 1), ("elementwise_task", 1)):
                assert ir.count(f"ftlpu.tensor.{op}") == count, op
            assert 'kind = "multiply"' in ir
        else:
            for impl, count in (("resident_mxm", 3), ("resident_silu", 1), ("resident_product", 1)):
                assert ir.count(f'implementation = "{impl}"') == count, impl
            for role in ("gate", "up", "down"):
                assert ir.count(f'role = "{role}"') == 1
            assert "ftlpu.schedule." not in ir and "ftlpu.tensor." not in ir
            assert ir.count("mxm_streams =") == 3
        for shape in (f"32x{hidden}xbf16", f"{hidden}x{intermediate}xi8",
                      f"{intermediate}x{hidden}xi8", f"32x{intermediate}xf32"):
            assert f"tensor<{shape}>" in ir, shape
        assert "ftlpu.kernel." not in ir
        for weight in ("gate_weight", "up_weight", "down_weight"):
            assert f'role = "{weight}"' in ir
    # A route that aliases the activation and weight inputs must be
    # rejected before scheduling, even when all shapes and SSA links match.
    activation = re.search(r"activation_e = (\d+) : i64", ir)[1]
    malformed = re.sub(r"weight_e = \d+ : i64", f"weight_e = {activation} : i64", ir, count=1)
    assert malformed != ir
    bad = args.output_dir / "bad-route.mlir"
    bad.write_text(malformed, encoding="utf8")
    result = subprocess.run([args.tool, "--input", bad, "--output", args.output_dir / "invalid.mlir",
                             "--pipeline", "ftlpu-verify-stream"], capture_output=True, text=True)
    assert result.returncode and "stream" in result.stderr.lower(), result.stderr
    binary = args.output_dir / "ffn.ftlpu"
    subprocess.run([args.compile, "--input", args.input, "--output", binary,
                    "--verify-icu-issues"], check=True)
    image = binary.read_bytes()
    replay = args.output_dir / "stream.ftlpu"
    subprocess.run([args.compile, "--input", args.output_dir / "ffn.stream.mlir",
                    "--input-stage", "stream", "--output", replay,
                    "--verify-icu-issues"], check=True)
    assert image == replay.read_bytes()
    plan = json.loads(Path(str(binary) + ".resource_plan.json").read_text())
    assert plan["strategy"] == ("native_paged_ffn" if paged else "native_compute"), plan
    assert plan["native_blocks"] == (8 if paged else 0), plan
    assert plan["physical_weight_buffers"] == 2 and plan["max_cycle"] > 0, plan
    assert image.count(b"NMX2") >= max(1, plan["native_blocks"])
    assert b"NVX1" in image


if __name__ == "__main__":
    main()
