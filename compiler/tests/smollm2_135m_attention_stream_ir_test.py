#!/usr/bin/env python3
"""Verifies attention lowers to a primitive, SSA-connected Stream task graph."""

import argparse
import re
import subprocess
from pathlib import Path


def run(tool: Path, input_path: Path, output_path: Path, pipeline: str, target_config: Path | None = None) -> None:
    subprocess.run(
        [
            str(tool),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--pipeline",
            pipeline,
            *(["--target-config", str(target_config), "--weight-bank", "1", "--icu-compression", "raw-macro"] if target_config else []),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.tool, args.input, args.output, "ftlpu-kernel-to-stream", args.target_config)
    text = args.output.read_text(encoding="utf-8")

    assert 'implementation = "resident_attention"' in text
    assert text.count("ftlpu.stream.region") == 1
    assert text.count('role = "matmul"') == 4
    assert text.count("mxm_streams =") == 4
    assert "weights = array<i64: 1, 2, 3, 4>" in text
    assert "heads = 9 : i64" in text and "kv_heads = 3 : i64" in text
    assert "dim = 64 : i64" in text
    assert not re.search(r'ftlpu\.(kernel|tensor|schedule|command)\.', text)
    run(args.tool, args.output, args.output.with_suffix(".verified.mlir"),
        "ftlpu-verify-stream", args.target_config)


if __name__ == "__main__":
    main()
