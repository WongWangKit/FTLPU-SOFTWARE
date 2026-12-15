#!/usr/bin/env python3
"""Checks that a non-model-specific W8A16 FFN lowers through every IR layer."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path


def lower(tool: Path, source: Path, output: Path, pipeline: str) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(tool), "--input", str(source), "--output", str(output),
         "--pipeline", pipeline],
        check=True,
    )
    return output.read_text(encoding="utf-8")


def require(text: str, values: list[str], layer: str) -> None:
    missing = [value for value in values if value not in text]
    if missing:
        raise AssertionError(f"{layer} IR is missing: {missing}")


def integer(text, name):
    match = re.search(rf"\b{name} = (\d+) : i64", text)
    if not match:
        raise AssertionError(f"missing {name}")
    return int(match[1])


def check_block_loads(schedule, command):
    # This checks the explicit ftlpu-opt Schedule -> raw Macro pipeline.
    # The direct NMX2/NVX1 binary path is covered by native_ffn_device_test.
    columns = integer(schedule, "tile_rows")
    expected = []
    for line in schedule.splitlines():
        if "ftlpu.schedule.mxm_load " not in line:
            continue
        require(line, ['weight_buffer_mode = "toggle_dim2"', 'weight_load_mode = "block"',
                       'weight_input_mode = "int8_dequant_bf16"', 'data_format = "bf16"'], "load")
        assert integer(line, "duration") == columns
        for group in range(integer(line, "group_count")):
            start = integer(line, "cycle") + group * integer(line, "group_interval")
            buffer = integer(line, "weight_buffer") ^ (group & 1)
            for i in range(columns):
                expected.append((integer(line, "unit_id"), start + i, buffer, columns - 1 - i))

    actual = []
    for line in command.splitlines():
        if "ftlpu.command.macro " not in line or integer(line, "kind") != 1:
            continue
        # MxmLoad uses bit 2 for the buffer, then the IW column field.
        assert integer(line, "instruction_kind") == 2
        word = int(re.search(r"words = \[(\d+)", line)[1])
        payload = [int(v) for v in re.search(r"payload = \[([^]]+)\]", line)[1].split(",")]
        _, start, count, interval, stride, outer, _, _, target = payload
        assert outer == 1 and target == 2 and start == integer(line, "cycle")
        if stride >= 1 << 31:
            stride -= 1 << 32
        for i in range(count):
            column = ((word >> 3) & 31) + i * stride
            actual.append((integer(line, "queue"), start + i * interval, (word >> 2) & 1, column))
    assert expected and sorted(actual) == sorted(expected), "incorrect IW cycle, buffer or column"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = args.input.read_text(encoding="utf-8")
    bf16 = "xbf16>" in source

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.input, args.output_dir / "ffn.stablehlo.mlir")

    kernel = lower(args.tool, args.input, args.output_dir / "ffn.kernel.mlir",
                   "ftlpu-stablehlo-to-kernel")
    require(kernel, ["ftlpu.kernel.matmul", "ftlpu.kernel.swish",
                     "ftlpu.kernel.elementwise", "k = 64 : i64",
                     "n = 128 : i64", "n = 64 : i64"], "Kernel")
    if "ftlpu.kernel.ffn" in kernel:
        raise AssertionError("FFN must be decomposed in public Kernel IR")
    if kernel.count("ftlpu.kernel.matmul") != 3:
        raise AssertionError("FFN must contain gate, up, and down matmuls")

    tensor = lower(args.tool, args.input, args.output_dir / "ffn.tensor.mlir",
                   "ftlpu-stablehlo-to-tensor")
    kernel_file = args.output_dir / "ffn.kernel.mlir"
    plan_file = args.output_dir / "ffn.plan.mlir"
    plan = lower(args.tool, kernel_file, plan_file, "ftlpu-kernel-to-plan")
    require(plan, ["ffn_interface =", "down_wave_columns =", "activation =", "result ="], "Plan")
    split_file = args.output_dir / "ffn.split.tensor.mlir"
    bind = [str(args.tool), "--pipeline", "ftlpu-plan-to-tensor", "--kernel-input",
            str(kernel_file), "--output", str(split_file), "--input"]
    subprocess.run([*bind, str(plan_file)], check=True)
    if lower(args.tool, kernel_file, args.output_dir / "ffn.one.tensor.mlir",
             "ftlpu-kernel-to-tensor").strip() != split_file.read_text(encoding="utf-8").strip():
        raise AssertionError("FFN physical Tensor differs after independent Plan replay")
    changed = args.output_dir / "ffn.invalid.plan.mlir"
    changed.write_text(re.sub(r"down_wave_columns = \d+", "down_wave_columns = 0", plan, count=1),
                       encoding="utf-8")
    result = subprocess.run([*bind, str(changed)], capture_output=True, text=True)
    if result.returncode == 0 or "saved FFN interface conflicts" not in result.stderr:
        raise AssertionError("FFN binding accepted a changed wave width or failed for another reason")
    down_weight_kind = 'kind = "w8a16_mxm_weight_wave_striped"'
    gate_layout = ('kind = "w8a16_mxm_weight_replicated"'
                   if integer(tensor, "mxms_per_hemisphere") > 1 else down_weight_kind)
    require(tensor, ["ftlpu.tensor.matmul_task", "ftlpu.tensor.swish_task",
                     "ftlpu.tensor.elementwise_task", gate_layout,
                     down_weight_kind,
                     'hemisphere = "both"'], "Tensor")
    if "ftlpu.tensor.ffn" in tensor:
        raise AssertionError("Tensor IR must not contain the legacy compound FFN op")

    stream = lower(args.tool, args.input, args.output_dir / "ffn.stream.mlir",
                   "ftlpu-stablehlo-to-stream")
    require(stream, ["ftlpu.stream.matmul_task", "ftlpu.stream.swish_task",
                     "ftlpu.stream.elementwise_task",
                     'kind = "multiply"', 'kind = "add_quant"',
                     'destination = "MXM.weight"',
                     f"stream_count = {integer(tensor, 'w8a16_weight_slice_count')} : i64",
                     "result_stream_counts = [4]"], "Stream")
    if not bf16:
        require(stream, ["ftlpu.stream.dequantize",
                         "stream_count = 4 : i64"], "Stream")
    if "ftlpu.stream.ffn" in stream:
        raise AssertionError("Stream IR must not contain the legacy compound FFN op")

    schedule = lower(args.tool, args.input, args.output_dir / "ffn.schedule.mlir",
                     "ftlpu-stablehlo-to-schedule")
    schedule_ops = (
        ["ftlpu.schedule.mem_transfer", "ftlpu.schedule.mxm_issue",
         "ftlpu.schedule.mxm_dequant", "ftlpu.schedule.vxm"]
        if bf16 else
        ["ftlpu.schedule.mem_read", "ftlpu.schedule.mxm_load",
         "ftlpu.schedule.mxm_compute", "ftlpu.schedule.vxm",
         "ftlpu.schedule.mem_write"]
    )
    require(schedule, schedule_ops, "Schedule")
    if bf16:
        require(schedule, ['data_format = "bf16"',
                           'cast_target = "bf16"'], "BF16 Schedule")

    command = lower(args.tool, args.input, args.output_dir / "ffn.command.mlir",
                    "ftlpu-stablehlo-to-commands")
    if bf16 and "ftlpu.command.macro " in command:
        require(command, ["ftlpu.command.binding", "ftlpu.command.vxm",
                          'element_type = "bf16"', 'cast_target = "bf16"',
                          'instruction_kind = 1 : i64, kind = 0 : i64',
                          'instruction_kind = 2 : i64, kind = 2 : i64',
                          'instruction_kind = 5 : i64, kind = 3 : i64'], "Macro")
        assert set(re.findall(r"scale_binding = (\d+) : i64", command)) == {"1", "2", "3"}
        check_block_loads(schedule, command)
        return
    require(schedule, ["weight_buffer = 1 : i64"], "Schedule")
    require(command, ["ftlpu.command.binding", "ftlpu.command.mem",
                      "ftlpu.command.mxm", "ftlpu.command.vxm"], "Command")
    iw_columns = []
    for line in command.splitlines():
        if 'opcode = "iw"' not in line:
            continue
        column = re.search(r"weight_column = (\d+) : i64", line)
        wave_count = re.search(r"wave_count = (\d+) : i64", line)
        wave_stride = re.search(
            r"wave_weight_column_stride = (-?\d+) : i64", line)
        if not column:
            continue
        count = int(wave_count.group(1)) if wave_count else 1
        stride = int(wave_stride.group(1)) if wave_stride else 0
        iw_columns.extend(
            int(column.group(1)) + wave * stride for wave in range(count))
        if len(iw_columns) >= 4:
            break
    expected_columns = [3, 2, 1, 0]
    if iw_columns[:4] != expected_columns:
        raise AssertionError(
            "MXM IW pulses do not follow the selected load mode's physical "
            f"column order {expected_columns}; got {iw_columns[:4]}")


if __name__ == "__main__":
    main()
