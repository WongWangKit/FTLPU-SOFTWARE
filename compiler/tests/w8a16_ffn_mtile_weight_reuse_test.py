#!/usr/bin/env python3
"""Checks M-tile weight reuse for a 128-token W8A16 FFN."""

import argparse
import re
import subprocess
from pathlib import Path


def lower(tool: Path, source: Path, output: Path,
          target_config: Path) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(tool), "--input", str(source), "--output", str(output),
         "--pipeline", "ftlpu-kernel-to-schedule",
         "--mxm-execution", "ws",
         "--target-config", str(target_config)],
        check=True,
    )
    return output.read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    args = parser.parse_args()

    schedule = lower(args.tool, args.input, args.output,
                     args.target_config)
    if "tensor<128x64xbf16>" not in schedule:
        raise AssertionError("M=128 FFN did not reach Schedule IR")

    explicit_iw_pulses = sum(
        1 for line in schedule.splitlines()
        if "ftlpu.schedule.mxm_issue" in line and 'opcode = "iw"' in line
    )
    if explicit_iw_pulses:
        raise AssertionError(
            "Down weight prefetch must use the same continuous four-cycle "
            f"MXM load as Gate/Up, got {explicit_iw_pulses} explicit IW pulses")
    malformed_loads = [
        line for line in schedule.splitlines()
        if "ftlpu.schedule.mxm_load" in line
        and ("duration = 4 : i64" not in line
             or "stream_count = 8 : i64" not in line
             or 'weight_input_mode = "int8_dequant_bf16"' not in line)
    ]
    if malformed_loads:
        raise AssertionError(
            "Every FFN weight tile must use a continuous four-cycle, "
            f"8-stream MXM-local-dequant load: {malformed_loads[:2]}")
    # Gate and Up use four N groups on each of two units. Down uses
    # two groups on each of four load trains. One train covers all M rows.
    loads = [line for line in schedule.splitlines() if "ftlpu.schedule.mxm_load " in line]
    groups = sorted(int(re.search(r"group_count = (\d+)", line)[1]) for line in loads)
    if groups != [2] * 4 + [4] * 4:
        raise AssertionError(f"unexpected weight load groups for M=128: {groups}")
    computes = [line for line in schedule.splitlines()
                if "ftlpu.schedule.mxm_issue " in line and 'opcode = "compute"' in line]
    if len(computes) != 40 or any("repeat_count = 32 : i64" not in line for line in computes):
        raise AssertionError("expected 40 compute trains of 32 rows")


if __name__ == "__main__":
    main()
