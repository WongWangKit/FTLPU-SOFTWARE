#!/usr/bin/env python3
"""Compile Qwen2.5 decode buckets and run the legacy IS test.

Native WS numerical tests use qwen2_5_native_cache_test.py with a device prefix.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from device_target import sxm_architecture


def run(
    command: list[str], phase: str, *, environment: dict[str, str] | None = None
) -> None:
    print(f"[{phase}] {' '.join(command)}", flush=True)
    subprocess.run(command, check=True, env=environment)


def require(text: str, marker: str, artifact: Path) -> None:
    if marker not in text:
        raise AssertionError(f"{artifact} is missing {marker!r}")


def verify_raw_staging_extent(stream_text: str, schedule_text: str, current_len: int) -> None:
    """Reject raw Q/K copies that touch unproduced per-lane staging rows."""
    placement = re.search(r'\brope_staging = \{([^}]*)\}', stream_text)
    if placement is None:
        raise AssertionError('WS decode is missing its raw Q/K staging allocation')
    integer = lambda text, name: int(re.search(r'\b'+name+r' = (-?\d+) : i64', text).group(1))
    base = integer(placement[1], 'base_row')
    end = base + integer(placement[1], 'instruction_count')
    bank = integer(placement[1], 'bank')
    slices = {int(x) for x in re.search(r'slices = \[([^]]+)\]', placement[1])[1].split(',')}
    qkv = next(line for line in schedule_text.splitlines()
               if 'ftlpu.schedule.timeline' in line and 'name = "qkv"' in line)
    qkv_end = integer(qkv, 'end')
    checked = 0
    for line in schedule_text.splitlines():
        if 'ftlpu.schedule.mem_transfer {' not in line:
            continue
        if (integer(line, 'cycle') >= qkv_end or integer(line, 'bank') != bank
            or integer(line, 'slice') not in slices
            or not base <= integer(line, 'address') < end):
            continue
        checked += 1
        # This entry's supported decode contract is one current token; its
        # physical token lane owns one row, irrespective of the padded MXM tile.
        if current_len == 1 and integer(line, 'repeat_count') != 1:
            raise AssertionError('raw Q/K copy accesses unproduced decode rows: '+line.strip())
    if not checked:
        raise AssertionError('WS decode has no raw Q/K MEM domain to validate')


def verify_resident_decode(stream_text, schedule, command, binary, args):
    """Resident attention carries row extents in its seven projection routes."""
    for field, expected in (("m", [1] * 7), ("stripe_rows", [1] * 7),
                            ("k", [1536] * 6 + [8960]),
                            ("n", [1536, 256, 256, 1536, 8960, 8960, 1536])):
        values = [int(x) for x in re.findall(rf"\b{field} = (\d+) : i64", stream_text)]
        if values != expected:
            raise AssertionError(f"invalid one-token {field} extents in resident routes: {values}")
    for artifact, op in ((schedule, "ftlpu.schedule.device_task"), (command, "ftlpu.command.device_task")):
        text = artifact.read_text(encoding="utf-8")
        require(text, op, artifact)
        require(text, 'implementation = "resident_attention"', artifact)
        require(text, 'ftlpu.icu_compression = "raw-macro"', artifact)
        require(text, f"ftlpu.decode_past_len = {args.past_len} : i64", artifact)
        require(text, f"ftlpu.decode_current_len = {args.current_len} : i64", artifact)
        require(text, f"ftlpu.kv_cache_capacity = {args.kv_cache_capacity} : i64", artifact)
        require(text, 'weights = array<i64: 2, 3, 4, 5, 10, 11, 12>', artifact)
        require(text, 'bias = array<i32: 6, 7, 8>', artifact)
    plan = json.loads(Path(str(binary) + ".resource_plan.json").read_bytes())
    if plan["strategy"] != "native_attention" or plan["native_blocks"] < 1 or plan["physical_weight_buffers"] < 1:
        raise AssertionError("missing native attention or weight buffers")
    image = binary.read_bytes()
    for marker in (b"NMX2", b"NVX3", b"key_cache", b"value_cache"):
        if marker not in image:
            raise AssertionError(f"missing native decode image marker {marker!r}")


def main() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opt", type=Path, required=True)
    parser.add_argument("--compile", type=Path, required=True)
    parser.add_argument("--runtime-test", type=Path, help="IS execution only")
    parser.add_argument("--icu-export", type=Path, help="IS execution only")
    parser.add_argument("--input", type=Path, required=True, help="one-token decoder Kernel IR")
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--sxm-architecture", choices=("fifo", "mem-buffered"),
                        help="require the specified target SXM architecture")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repository_root / "results" / "qwen2_5_decoder_layer_decode",
    )
    parser.add_argument("--weight-bank", type=int, choices=(0, 1), default=1)
    parser.add_argument("--past-len", type=int, default=32)
    parser.add_argument("--current-len", type=int, default=1)
    parser.add_argument("--kv-cache-capacity", type=int, default=256)
    parser.add_argument(
        "--mxm-execution", choices=("auto", "ws", "is"),
        default="auto",
    )
    parser.add_argument(
        "--projection-rope-overlap", choices=("on", "off"), default="off"
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="stop after producing and structurally checking the ICU binary",
    )
    args = parser.parse_args()
    hardware = json.loads(args.target_config.read_text(encoding="utf-8"))
    architecture = sxm_architecture(args.target_config)
    if args.sxm_architecture and args.sxm_architecture != architecture:
        parser.error(f"requested SXM {args.sxm_architecture} differs from target {architecture}")
    if args.mxm_execution == "auto":
        # Match the compiler's Auto policy: WS unless IS is explicitly chosen.
        args.mxm_execution = "ws"
    if not args.compile_only:
        if args.mxm_execution == "ws":
            parser.error("WS buckets require --compile-only here. Run qwen2_5_native_cache_test.py "
                         "--suite decode for native past32 device execution.")
        if not args.runtime_test or not args.icu_export:
            parser.error("IS execution requires --runtime-test and --icu-export")
    if args.past_len <= 0 or args.current_len <= 0:
        raise ValueError("decode lengths must be positive")
    if args.past_len % 32 != 0:
        raise ValueError("decode bucket past length must be a multiple of 32")
    if args.current_len != 1:
        raise ValueError("the decode bucket fixture currently emits one token")
    if args.past_len + args.current_len > args.kv_cache_capacity:
        raise ValueError("decode token does not fit in the KV-cache capacity")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    kernel_source = args.output_dir / "decoder.kernel.mlir"
    stream = args.output_dir / "decoder.stream.mlir"
    schedule = args.output_dir / "decoder.schedule.mlir"
    command = args.output_dir / "decoder.command.mlir"
    binary = args.output_dir / "decoder.ftlpu"
    linked_binary = args.output_dir / "decoder.linked.ftlpu"
    fixture = args.output_dir / "fixture"
    pre_execution = args.output_dir / "pre_execution"
    kv_dump = args.output_dir / "kv"
    runtime_icu_programs = args.output_dir / "runtime_icu_programs"
    runtime_pipeline = args.output_dir / "pipeline.csv"
    # Preserve the exact input in the run directory. The one-token
    # fixture has its own ABI, including each projection's M dimension.
    if args.input.resolve() != kernel_source.resolve():
        shutil.copyfile(args.input, kernel_source)

    common = [
        *(["--sxm-architecture", "fifo"] if architecture == "fifo" else []),
        # Match ftlpu-compile's resident WS ABI at the Kernel -> Plan boundary.
        *(["--icu-compression", "raw-macro"] if args.mxm_execution == "ws" else []),
        "--mxm-execution", args.mxm_execution,
        "--ffn-schedule", "fused",
        "--projection-rope-overlap", args.projection_rope_overlap,
        "--target-config", str(args.target_config),
        "--weight-bank", str(args.weight_bank),
        "--kv-cache-capacity", str(args.kv_cache_capacity),
        "--decode-past-len", str(args.past_len),
        "--decode-current-len", str(args.current_len),
    ]
    run([
        str(args.opt), "--input", str(kernel_source), "--output", str(stream),
        "--pipeline", "ftlpu-kernel-to-stream", *common,
    ], "kernel-to-decode-stream")
    run([
        str(args.opt), "--input", str(stream), "--output", str(schedule),
        "--pipeline", "ftlpu-stream-to-schedule", *common,
    ], "decode-stream-to-schedule")
    run([
        str(args.opt), "--input", str(schedule), "--output", str(command),
        "--pipeline", "ftlpu-schedule-to-commands", *common,
    ], "decode-schedule-to-icu-commands")
    run([
        str(args.compile), "--input", str(command),
        "--output", str(binary), "--input-stage", "command",
        "--icu-compression", "raw-macro",
        *(["--verify-icu-issues"] if args.mxm_execution == "ws" else []),
        "--target-config", str(args.target_config),
        "--mxm-execution", args.mxm_execution,
        "--weight-bank", str(args.weight_bank),
        "--kv-cache-capacity", str(args.kv_cache_capacity),
    ], "icu-commands-to-binary")

    stream_text = stream.read_text(encoding="utf-8")
    if args.mxm_execution == "ws":
        require(stream_text, 'ftlpu.mxm_execution_policy = "ws"', stream)
        require(stream_text, "tensor<1x1536xbf16>", stream)
        command_text = command.read_text(encoding="utf-8")
        require(command_text, 'ftlpu.command_lowering = "direct"', command)
        if 'implementation = "resident_attention"' in stream_text:
            verify_resident_decode(stream_text, schedule, command, binary, args)
        else:
            verify_raw_staging_extent(stream_text, schedule.read_text(encoding="utf-8"), args.current_len)
            require(command_text, "ftlpu.command.macro", command)
            require(command_text, "ftlpu.command.weight_page", command)
            require(command_text, "ftlpu.command.native_vxm_program", command)
        print(f"Qwen2.5-1.5B WS decode compiled: {binary}", flush=True)
        return
    require(stream_text, f"ftlpu.decode_past_len = {args.past_len} : i64", stream)
    require(stream_text,
            f"ftlpu.decode_current_len = {args.current_len} : i64", stream)
    require(stream_text, 'ftlpu.mxm_execution_policy = "is"', stream)
    require(stream_text, "tensor<1x1536xbf16>", stream)
    require(stream_text, 'kind = "fp16_rope_table_decode_compact"', stream)
    rope_mirror = re.search(
        r"rope_mirror = \{[^}]*base_row = (\d+) : i64", stream_text
    )
    physical_input_rows = 4 * (1536 // 32)
    if rope_mirror is None or int(rope_mirror.group(1)) < physical_input_rows:
        raise AssertionError(
            f"{stream} places the initialized RoPE mirror inside the live "
            f"one-token activation tile [0, {physical_input_rows})"
        )
    schedule_text = schedule.read_text(encoding="utf-8")
    input_binding = re.search(
        r'ftlpu\.schedule\.binding %arg0 .*instruction_count = (\d+) : i64, '
        r'kind = "fp16_mxm_distributed_16", slices = \[([^]]+)\]',
        schedule_text,
    )
    if (input_binding is None
        or int(input_binding.group(1)) <= 0
        or [int(s.strip()) for s in input_binding.group(2).split(",")]
            != list(range(16))):
        raise AssertionError(
            f"{schedule} does not reserve the full 16-slice physical input span"
        )
    compute_domains = [
        line for line in schedule_text.splitlines()
        if "ftlpu.schedule.mxm_issue" in line and 'opcode = "compute"' in line
    ]
    wide_mxm = hardware["topology"]["tiles_per_slice"] == 4
    if wide_mxm:
        if not any(
            "group_count = 24 : i64" in line
            and "wave_count = 48 : i64" in line
            and "wave_interval = 6 : i64" in line
            for line in compute_domains
        ):
            raise AssertionError(
                f"{schedule} does not use the compact 6-cycle Q projection cadence"
            )
        if not any(
            "group_count = 24 : i64" in line
            and "wave_count = 48 : i64" in line
            and "wave_interval = 8 : i64" in line
            for line in compute_domains
        ):
            raise AssertionError(
                f"{schedule} does not use the legal 8-cycle O projection cadence"
            )
    elif not any("group_count = 96 : i64" in line
                 and "group_interval = 6 : i64" in line
                 for line in compute_domains):
        raise AssertionError(f"{schedule} has no compact LPU16 Q projection")
    schedule_lines = schedule_text.splitlines()
    key_start = next(
        index for index, line in enumerate(schedule_lines)
        if "ftlpu.schedule.mem_transfer" in line
        and "address_binding = 3 : i64" in line
        and 'opcode = "read"' in line
    )
    output_start = next(
        index for index, line in enumerate(schedule_lines[key_start:], key_start)
        if "ftlpu.schedule.mem_transfer" in line
        and "address_binding = 5 : i64" in line
        and 'opcode = "read"' in line
    )
    key_section = schedule_lines[key_start:output_start]

    def integer_attr(line: str, name: str, default: int = -1) -> int:
        match = re.search(rf"\b{re.escape(name)} = (-?\d+) : i64", line)
        return int(match.group(1)) if match else default

    native4_compute_domains: dict[int, list[str]] = {}
    for line in schedule_lines:
        if (
            "ftlpu.schedule.mxm_issue" not in line
            or 'is_mode = "is-block"' not in line
            or 'opcode = "is_stream_compute"' not in line
            or integer_attr(line, "unit_id") != 0
        ):
            continue
        repeat_count = integer_attr(line, "repeat_count")
        native4_compute_domains.setdefault(repeat_count, []).append(line)
    hardware = json.loads(args.target_config.read_text(encoding="utf-8"))
    accumulator_rows = (hardware["mxm"]["accum_contexts"]
                        * hardware["topology"]["tiles_per_slice"]
                        * hardware["topology"]["lanes_per_tile"])
    if not native4_compute_domains or any(
        count > accumulator_rows for count in native4_compute_domains
    ):
        raise AssertionError("native4 decode output batch exceeds ACC capacity")
    for local_waves, domains in native4_compute_domains.items():
        expected_interval = (local_waves
                             + hardware["topology"]["tiles_per_slice"])
        if not domains or any(
            integer_attr(line, "wave_count", 1) <= 1
            or integer_attr(line, "wave_interval", 1) != expected_interval
            or integer_attr(line, "group_count", 1) != 2
            or integer_attr(line, "group_interval", 1)
                != integer_attr(line, "wave_count", 1) * expected_interval
            for line in domains
        ):
            raise AssertionError(
                "native4 MXM reductions are not covered by one affine K-loop "
                f"descriptor per page: waves={local_waves}, "
                f"expected_interval={expected_interval}"
            )
    # Each hemisphere must drain Gate, Up and Down in full, clearing ACC
    # before the next output batch. This also checks the non-full final batch.
    expected_drains = sorted(
        count for count, domains in native4_compute_domains.items()
        for _ in domains
    )
    for unit in (0, 1):
        computes = [line for line in schedule_lines
                    if "ftlpu.schedule.mxm_issue" in line
                    and 'opcode = "is_stream_compute"' in line
                    and integer_attr(line, "unit_id") == unit]
        if sorted(integer_attr(line, "repeat_count") for line in computes) != expected_drains:
            raise AssertionError(f"unit {unit} omitted an FFN K-loop batch")
        dequants = [line for line in schedule_lines
                    if "ftlpu.schedule.mxm_dequant" in line
                    and integer_attr(line, "unit_id") == unit
                    and integer_attr(line, "scale_binding") in (10, 11, 12)]
        domain_shape = lambda line: tuple(
            integer_attr(line, name, 1) for name in
            ("cycle", "repeat_count", "wave_count", "wave_interval",
             "group_count", "group_interval")
        )
        if sorted(map(domain_shape, dequants)) != sorted(map(domain_shape, computes)):
            raise AssertionError(f"unit {unit} dequant does not cover each FFN affine K-loop")
        drains = [line for line in schedule_lines
                  if "ftlpu.schedule.mxm_issue" in line
                  and 'opcode = "accumulator_read"' in line
                  and 'accumulator_output_format = "bf16"' in line
                  and integer_attr(line, "unit_id") == unit]
        if sorted(integer_attr(line, "repeat_count") for line in drains) != expected_drains:
            raise AssertionError(f"unit {unit} does not drain every FFN output batch")
        if any(integer_attr(line, "accumulator_address") != 0
               or "accumulator_clear = true" not in line for line in drains):
            raise AssertionError("FFN batches must clear and reuse ACC from row zero")

    key_raw_queues = {
        (integer_attr(line, "hemisphere"), integer_attr(line, "slice"),
         integer_attr(line, "bank"))
        for line in key_section
        if "ftlpu.schedule.mem_transfer" in line
        and 'opcode = "write"' in line
        and integer_attr(line, "packed_stream") in (32, 33)
        and integer_attr(line, "bank") == 1
        and integer_attr(line, "slice") < 8
    }
    expected_key_raw_queues = {
        *((0, slice_id, 1) for slice_id in range(4)),
        *((1, slice_id, 1) for slice_id in range(4, 8)),
    }
    if key_raw_queues != expected_key_raw_queues:
        raise AssertionError(
            "decode Key projection omitted a raw staging half: "
            f"observed={sorted(key_raw_queues)}, "
            f"expected={sorted(expected_key_raw_queues)}"
        )
    output_weight_reads = [
        line for line in schedule_lines
        if "ftlpu.schedule.mem_transfer" in line
        and "address_binding = 5 : i64" in line
        and 'opcode = "read"' in line
    ]
    output_weight_queues = {
        (integer_attr(line, "hemisphere"), integer_attr(line, "slice"))
        for line in output_weight_reads
    }
    if wide_mxm:
        if len(output_weight_reads) != 16 or len(output_weight_queues) != 16 or not all(
            "group_count = 24 : i64" in line
            and "wave_count = 48 : i64" in line
            and "wave_interval = 8 : i64" in line
            for line in output_weight_reads
        ):
            raise AssertionError(
                f"{schedule} does not keep one closed-form O-weight MEM read per "
                "hemisphere/ICU"
            )
    elif not output_weight_reads or any(
        integer_attr(line, "wave_count", 1) <= 1
        or integer_attr(line, "weight_page", -1) < 0
        for line in output_weight_reads
    ):
        raise AssertionError(f"{schedule} has no paged LPU16 O-weight MEM read")
    command_text = command.read_text(encoding="utf-8")
    require(command_text, 'ftlpu.command_lowering = "direct"', command)
    require(command_text, 'role = "state.kv.key"', command)
    require(command_text, 'role = "state.kv.value"', command)
    require(command_text, "ftlpu.command.macro", command)
    require(command_text, 'opcode = "is_load_activation"', command)
    require(command_text, 'opcode = "is_stream_compute"', command)
    require(command_text, 'is_mode = "is-block"', command)
    require(command_text, "ftlpu.command.native_vxm_program", command)
    require(command_text, "ftlpu.command.weight_page", command)

    ffn_bank_b = (args.weight_bank + 1) % 2
    expected_ffn_banks = {
        10: ffn_bank_b,       # Gate: opposite the Attention epoch.
        11: args.weight_bank, # Up: alternate bank while Gate computes.
        12: ffn_bank_b,       # Down: alternate back while Up computes.
    }
    for binding_index, expected_bank in expected_ffn_banks.items():
        line = next(
            line for line in command_text.splitlines()
            if "ftlpu.command.binding" in line
            and f"index = {binding_index} : i64" in line
            and "paged_weight = true" in line
        )
        banks_match = re.search(r"\bpage_banks = \[([^]]*)\]", line)
        if banks_match is None:
            raise AssertionError(
                f"decode FFN binding {binding_index} has no physical page bank"
            )
        banks = [
            int(value.strip())
            for value in banks_match.group(1).split(",")
            if value.strip()
        ]
        bank_pattern_valid = (
            banks == [expected_bank] if wide_mxm
            else bool(banks) and all(
                bank == (expected_bank + page) % 2
                for page, bank in enumerate(banks)
            )
        )
        if not bank_pattern_valid or integer_attr(line, "bank") != expected_bank:
            raise AssertionError(
                "decode FFN epochs do not ping-pong physical SRAM banks: "
                f"binding={binding_index}, placement_bank="
                f"{integer_attr(line, 'bank')}, page_banks={banks}, "
                f"expected={[expected_bank]}"
            )
        if binding_index == 10 and "runtime_prefetch = true" not in line:
            raise AssertionError(
                "decode Gate page was folded into the Attention startup "
                "barrier instead of being prefetched while Attention runs"
            )

    paged_weight_lines = [
        line for line in command_text.splitlines()
        if "ftlpu.command.binding" in line and "paged_weight = true" in line
    ]
    for line in paged_weight_lines:
        storage_match = re.search(r"\bpage_storage_slices = \[([^]]*)\]", line)
        if storage_match is None:
            raise AssertionError("paged decode weight has no physical slice pool")
        storage_slices = {
            int(value.strip())
            for value in storage_match.group(1).split(",")
            if value.strip()
        }
        if not storage_slices or min(storage_slices) < 20:
            raise AssertionError(
                "decode weight page escaped the dedicated weight MEM slices: "
                f"{sorted(storage_slices)}"
            )

    probability_pack_line = next(
        line for line in command_text.splitlines()
        if "ftlpu.command.binding" in line
        and 'name = "attention.probability_pack"' in line
    )
    probability_pack_slices_match = re.search(
        r"\bslices = \[([^]]*)\]", probability_pack_line
    )
    if probability_pack_slices_match is None:
        raise AssertionError("decode probability pack has no physical slices")
    probability_pack_slices = {
        int(value.strip())
        for value in probability_pack_slices_match.group(1).split(",")
        if value.strip()
    }
    gate_page_line = next(line for line in paged_weight_lines
                          if "index = 10 : i64" in line)
    gate_slices = {int(value.strip()) for value in re.search(
        r"\bpage_storage_slices = \[([^]]*)\]", gate_page_line
    ).group(1).split(",") if value.strip()}
    # The pack may use activation slices, or the released Attention bank.
    # What matters is disjointness from Gate's concurrently prefetched page.
    if not probability_pack_slices or (
        integer_attr(probability_pack_line, "bank")
            == integer_attr(gate_page_line, "bank")
        and not probability_pack_slices.isdisjoint(gate_slices)
    ):
        raise AssertionError(
            "decode probability pack overlaps the prefetched Gate page: "
            f"bank={integer_attr(probability_pack_line, 'bank')}, "
            f"slices={sorted(probability_pack_slices)}"
        )

    def binding_placement(name: str) -> tuple[int, int, int, set[int]]:
        line = next(
            line for line in command_text.splitlines()
            if "ftlpu.command.binding" in line and f'name = "{name}"' in line
        )
        bank = integer_attr(line, "bank")
        base = integer_attr(line, "base_row")
        count = integer_attr(line, "instruction_count")
        slices_match = re.search(r"\bslices = \[([^]]*)\]", line)
        if bank < 0 or base < 0 or count <= 0 or slices_match is None:
            raise AssertionError(f"cannot parse {name} placement from {command}")
        slices = {
            int(value.strip())
            for value in slices_match.group(1).split(",")
            if value.strip()
        }
        return bank, base, base + count, slices

    rope_bank, rope_begin, rope_end, rope_slices = binding_placement(
        "rope.cos_sin"
    )
    key_bank, key_begin, key_end, key_slices = binding_placement(
        "attention.key_cache"
    )
    if (
        rope_bank == key_bank
        and not rope_slices.isdisjoint(key_slices)
        and max(rope_begin, key_begin) < min(rope_end, key_end)
    ):
        raise AssertionError(
            "decode RoPE table overlaps persistent Key cache: "
            f"rope=bank{rope_bank}{sorted(rope_slices)}[{rope_begin},{rope_end}), "
            f"key=bank{key_bank}{sorted(key_slices)}[{key_begin},{key_end})"
        )

    if args.compile_only:
        print(
            "Qwen2.5-1.5B decode bucket compiled: "
            f"past={args.past_len}, current={args.current_len}, "
            f"capacity={args.kv_cache_capacity}, binary={binary}",
            flush=True,
        )
        return

    fixture_script = Path(__file__).with_name(
        "qwen2_5_1_5b_decode_cmodel_fixture.py"
    )
    run([
        sys.executable, str(fixture_script),
        "--output-dir", str(fixture),
        "--capacity", str(args.kv_cache_capacity),
        "--past-len", str(args.past_len),
    ], "generate-ddr-fixture")
    runtime_environment = os.environ.copy()
    runtime_environment["FTLPU_QWEN_SXM_ARCHITECTURE"] = architecture
    runtime_environment["FTLPU_QWEN_C2C_LINKED_BINARY"] = str(
        linked_binary.resolve()
    )
    runtime_environment["FTLPU_QWEN_C2C_PRE_EXECUTION_DIR"] = str(
        pre_execution.resolve()
    )
    runtime_environment["FTLPU_QWEN_KV_DUMP_DIR"] = str(kv_dump.resolve())
    runtime_environment["FTLPU_QWEN_PIPELINE_CSV"] = str(
        runtime_pipeline.resolve()
    )
    run(
        [str(args.runtime_test), str(binary), str(fixture)],
        "icu-cmodel-decode",
        environment=runtime_environment,
    )
    with runtime_pipeline.open(newline="", encoding="utf-8") as stream:
        pipeline_rows = list(csv.DictReader(stream))
    attention_prefetch_end = max(
        int(row["end"])
        for row in pipeline_rows
        if row["resource"] == "C2C.E.Prefetch"
        and "phase=pre_execution" in row["detail"]
    )
    gate_prefetch = next(
        row for row in pipeline_rows
        if row["resource"] == "C2C.E.Prefetch"
        and "bindings=10 " in row["detail"]
    )
    first_mxm_issue = min(
        int(row["start"])
        for row in pipeline_rows
        if row["resource"] == "MXM.E0.Load"
    )
    gate_prefetch_start = int(gate_prefetch["start"])
    gate_prefetch_end = int(gate_prefetch["end"])
    first_gate_compute = min(
        int(row["start"])
        for row in pipeline_rows
        if row["resource"] == "MXM.E0.Compute"
        and row["detail"].startswith("Decode ")
    )
    attention_compute_overlaps_gate = any(
        row["resource"] == "MXM.E0.Compute"
        and row["detail"].startswith("Compute ")
        and int(row["start"]) < gate_prefetch_end
        and int(row["end"]) > gate_prefetch_start
        for row in pipeline_rows
    )
    if not (
        attention_prefetch_end <= first_mxm_issue
        and gate_prefetch_start < gate_prefetch_end <= first_gate_compute
        and attention_compute_overlaps_gate
    ):
        raise AssertionError(
            "Gate prefetch did not overlap Attention compute before Gate execution: "
            f"attention_ready={attention_prefetch_end}, "
            f"first_mxm={first_mxm_issue}, gate_prefetch="
            f"[{gate_prefetch_start}, {gate_prefetch_end}), "
            f"first_gate_compute={first_gate_compute}, "
            f"attention_overlap={attention_compute_overlaps_gate}"
        )
    run([
        str(args.icu_export), str(linked_binary), str(runtime_icu_programs),
        "--compute-imem-segments",
        "--pre-execution-dir", str(pre_execution),
    ], "export-runtime-icu-programs")

    print(
        "Qwen2.5-1.5B ICU/CModel decode passed: "
        f"past={args.past_len}, current={args.current_len}, "
        f"capacity={args.kv_cache_capacity}, binary={binary}",
        flush=True,
    )


if __name__ == "__main__":
    main()
