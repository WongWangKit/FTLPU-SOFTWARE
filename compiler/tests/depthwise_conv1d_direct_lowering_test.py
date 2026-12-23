#!/usr/bin/env python3
"""Checks generic kernel-4 depthwise Conv1D through the real lowering path."""

from __future__ import annotations

import re
import argparse
import subprocess
from pathlib import Path


def run(tool: Path, source: Path, output: Path, pipeline: str) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(tool), "--input", str(source), "--output", str(output),
         "--pipeline", pipeline],
        check=True,
    )
    return output.read_text(encoding="utf-8")


def require(text: str, values: list[str], stage: str) -> None:
    missing = [value for value in values if value not in text]
    if missing:
        raise AssertionError(f"{stage} is missing {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    tensor = run(args.tool, args.input, args.output_dir / "conv.tensor.mlir",
                 "ftlpu-kernel-to-tensor")
    require(tensor, ["ftlpu.tensor.depthwise_conv1d_task",
                     'lowering = "direct_closed_form"',
                     "scratch_allocations"], "Tensor IR")

    stream = run(args.tool, args.input, args.output_dir / "conv.stream.mlir",
                 "ftlpu-kernel-to-stream")
    require(stream, ["ftlpu.stream.sequence", "ftlpu.stream.step", "ports = array<i64: 32, 34"], "Stream IR")

    schedule = run(args.tool, args.input, args.output_dir / "conv.schedule.mlir",
                   "ftlpu-kernel-to-schedule")
    require(schedule, ["ftlpu.schedule.mem_transfer", "ftlpu.schedule.native_vxm_frames",
                       'name = "depthwise_conv1d"'], "Schedule IR")
    frames = [line for line in schedule.splitlines() if "ftlpu.schedule.native_vxm_frames " in line]
    def counts(opcode):
        return [int(re.search(r"resident_count = (\d+)", line)[1]) for line in frames
                if f"local_words = array<i32: {opcode}," in line]
    # Four valid tap ranges and a final SiLU multiply. No padded input
    # participates in arithmetic and narrowing happens only after SiLU.
    assert counts(3) == [32, 31, 30, 29, 32]
    assert counts(1) == [31, 30, 29]
    assert "global_word = 353 " in frames[-1]
    assert "ftlpu.schedule.vxm " not in schedule
    if 'opcode = "fma"' in schedule or 'opcode = "fms"' in schedule:
        raise AssertionError("depthwise schedule still contains fused VXM opcodes")
    if "depthwise_conv1d_task" in schedule:
        raise AssertionError("depthwise task survived direct schedule lowering")
    if "qwen" in schedule.lower() or "deltanet" in schedule.lower():
        raise AssertionError("model-specific operation leaked into hardware IR")

    command = run(args.tool, args.input, args.output_dir / "conv.command.mlir",
                  "ftlpu-kernel-to-commands")
    require(command, ["ftlpu.command.macro",
                      "ftlpu.command.native_vxm_program",
                      'name = "depthwise_conv1d"'], "Command IR")
    if "depthwise_conv1d_task" in command:
        raise AssertionError("depthwise task survived command lowering")
    if "qwen" in command.lower() or "deltanet" in command.lower():
        raise AssertionError("model-specific operation leaked into command IR")

    print("generic DepthwiseConv1D lowered Kernel -> Tensor -> Stream -> "
          "Schedule -> Command")


if __name__ == "__main__":
    main()
