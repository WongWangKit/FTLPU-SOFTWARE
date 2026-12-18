"""Check W8A16 FFN placements, task graph and native ICU image round trip."""

import argparse
import json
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
                        "--pipeline", f"ftlpu-kernel-to-{stage}"], check=True)
        ir = out.read_text(encoding="utf-8")
        # Stream IR splits Down across two units and combines the partials.
        split = int(stage == "stream")
        for op, count in (("matmul_task", 3 + split), ("swish_task", 1), ("elementwise_task", 1 + split)):
            assert ir.count(f"ftlpu.{stage}.{op}") == count, (stage, op)
        for shape in (f"32x{hidden}xbf16", f"{hidden}x{intermediate}xi8",
                      f"{intermediate}x{hidden}xi8", f"32x{intermediate}xf32"):
            assert f"tensor<{shape}>" in ir, shape
        assert 'kind = "multiply"' in ir and "ftlpu.kernel." not in ir
        if stage == "tensor":
            assert ir.count('kind = "w8a16_mxm_weight_replicated"') == 2
            assert ir.count('kind = "w8a16_mxm_weight_wave_striped"') == 1
        else:
            assert ir.count("ftlpu.stream.route") == 7 and 'kind = "add_quant"' in ir

    binary = args.output_dir / "ffn.ftlpu"
    subprocess.run([args.compile, "--input", args.input, "--output", binary,
                    "--verify-icu-issues"], check=True)
    image = binary.read_bytes()
    plan = json.loads(Path(str(binary) + ".resource_plan.json").read_text())
    assert plan["strategy"] == ("native_paged_ffn" if paged else "native_compute"), plan
    assert plan["native_blocks"] == (8 if paged else 0), plan
    assert plan["physical_weight_buffers"] == 2 and plan["max_cycle"] > 0, plan
    assert image.count(b"NMX2") >= max(1, plan["native_blocks"])
    assert b"NVX1" in image


if __name__ == "__main__":
    main()
