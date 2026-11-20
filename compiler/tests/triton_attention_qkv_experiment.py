"""Compare Q, K and joint QKV Triton tiling on the paged Attention fixture."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from triton_attention_v_experiment import (
    BLOCKS, COMPILER, H, M, N, attention_fixture, export_ttir, fp32, import_projection,
    read_command_layout, run, summarize_trace, write_manifest,
)
from make_triton_tuning_table import score, target_config_digest, write_json


PROJECTIONS = {"q": H, "k": N, "v": N}
WEIGHT_READ = re.compile(r"\baddress_binding = ([234]) : i64,")


def read_schedule(path):
    text = path.read_text(encoding="utf-8")
    reads = {role: Counter() for role in PROJECTIONS}
    remaining = Counter()
    for line in text.splitlines():
        binding = (WEIGHT_READ.search(line) if 'ftlpu.schedule.mem_transfer ' in line
                   and 'opcode = "read"' in line else None)
        if binding:
            reads["qkv"[int(binding[1]) - 2]][line.strip()] += 1
        else:
            remaining[line] += 1
    return re.search(r'\babi = "(0x[0-9a-f]+)"', text)[1], reads, remaining


def make_case(root, role, bn, descriptors):
    name = f"{role}-n{bn}" if bn else "baseline"
    folder = root / name
    folder.mkdir(exist_ok=True)
    flags = []
    if bn:
        manifest = folder / "triton-kernels.json"
        write_manifest(manifest, [descriptors[width, bn]
                                  for width in sorted({PROJECTIONS[p] for p in role})])
        flags = ["--triton-kernels", manifest, "--triton-block-n", bn,
                 "--triton-attention-projections", role]
    return name, role, bn, folder, flags


def execute(case, args, root, common):
    name, role, bn, folder, flags = case
    schedule = folder / "attention.schedule.mlir"
    run([args.opt, *common, *flags, "--pipeline", "ftlpu-stablehlo-to-schedule",
         "--output", schedule], folder / "schedule.log")
    commands = folder / "attention.commands.mlir"
    run([args.opt, *common, *flags, "--pipeline", "ftlpu-stablehlo-to-commands",
         "--output", commands], folder / "commands.log")
    binary = folder / "attention.ftlpu"
    run([args.compile, *common, *flags, "--output", binary], folder / "compile.log")
    context = ""
    if bn:
        log = (folder / "compile.log").read_text(encoding="utf-8")
        selections = re.findall(r"Triton selected \S+ (\S+) BLOCK_N=(\d+) BLOCK_K=32 context=(\S+)", log)
        if len(selections) != 1 or selections[0][:2] != (f"attention_{role}", str(bn)):
            raise AssertionError(f"{name}: unexpected Triton selection {selections}")
        context = selections[0][2]
    trace = folder / "execution.csv"
    stdout = run([args.runner, binary, root / "inputs.txt", folder / "result", trace],
                 folder / "run.log")
    if ("host_operations=0" not in stdout or not re.search(r"weight_page_prefetches=[1-9]", stdout)):
        raise AssertionError(f"{name}: expected paged on-device execution")
    frontend = re.search(r"Session frontend: macro_queues=(\d+).*?descriptors=(\d+)", stdout)
    if args.icu_compression == "macro" and (not frontend or not int(frontend[1])):
        raise AssertionError(f"{name}: CModel did not load Macro queues")
    with trace.open(encoding="utf-8", newline="") as stream:
        invocations = [int(event["end"]) - int(event["start"]) for event in csv.DictReader(stream)
                       if event["resource"] == "Session.Invocation"]
    if len(invocations) != 1:
        raise AssertionError(f"{name}: expected one Attention invocation")
    print(f"{name}: {invocations[0]} invocation cycles", flush=True)
    return dict(case=name, block_n=bn, runtime=stdout.strip(), attention_context=context,
                invocation_cycles=invocations[0], instruction_image_bytes=binary.stat().st_size,
                macro_queues=int(frontend[1]) if frontend else 0,
                macro_descriptors=int(frontend[2]) if frontend else 0,
                image_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), **summarize_trace(trace))


def verify(root, records, expected):
    native = root / "baseline"
    abi, base_reads, base_remaining = read_schedule(native / "attention.schedule.mlir")
    base_layout = read_command_layout(native / "attention.commands.mlir")
    base_bits = np.fromfile(native / "result.0.bin", dtype="<u2").reshape(M, H)
    by_case = {}
    for record in records:
        name = record["case"]
        folder = root / name
        candidate_abi, reads, remaining = read_schedule(folder / "attention.schedule.mlir")
        if (abi != candidate_abi or remaining != base_remaining
                or read_command_layout(folder / "attention.commands.mlir") != base_layout):
            raise AssertionError(f"{name}: changed paging, RoPE staging or non-projection schedule")
        for p in PROJECTIONS:
            if reads[p] != base_reads[p]:
                raise AssertionError(f"{name}: fragmented the fixture's affine {p} weight reads")
        bits = np.fromfile(folder / "result.0.bin", dtype="<u2").reshape(M, H)
        actual = fp32(bits)
        mismatch = int(np.count_nonzero(bits != base_bits))
        nrmse = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
        if mismatch or not np.isfinite(actual).all() or nrmse >= .03:
            raise AssertionError(f"{name}: BF16 mismatches={mismatch}, NRMSE={nrmse}")
        record.update(nrmse=nrmse, mismatches_from_baseline=mismatch,
                      weight_read_domains={p: sum(events.values()) for p, events in reads.items()})
        by_case[name] = record
    return abi, by_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("opt", "compile", "runner", "target-config", "output-dir"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--icu-compression", choices=("none", "macro"), default="none")
    parser.add_argument("--qkv-only", action="store_true", help="measure native and joint QKV")
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    expected = attention_fixture(root)
    common = ["--input", root / "attention.stablehlo.mlir", "--weight-bank", 1,
              "--attention-schedule", "fused", "--projection-rope-overlap", "off",
              "--mxm-execution", "vector", "--target-config", args.target_config,
              "--icu-compression", args.icu_compression]
    os.environ["FTLPU_FILE_RUNNER_MODEL_SESSION"] = "1"
    os.environ["FTLPU_SESSION_BENCHMARK"] = "1"
    descriptors = {}
    for width in (H, N):
        for bn in BLOCKS:
            ttir = root / f"linear-{width}-n{bn}.ttir"
            export_ttir(ttir, M, width, H, bn, 32, 1.0)
            descriptors[width, bn] = import_projection(ttir, width // bn)

    records, sweeps = [], []
    roles = ("qkv",) if args.qkv_only else ("q", "k", "qkv")
    phases = (roles,) if args.qkv_only else (roles[:2], roles[2:])
    base = make_case(root, "", None, descriptors)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for phase in phases:
            cases = [make_case(root, role, bn, descriptors) for role in phase for bn in BLOCKS]
            if not records:
                cases.insert(0, base)
            futures = [pool.submit(execute, case, args, root, common) for case in cases]
            records.extend(future.result() for future in futures)
            abi, by_case = verify(root, records, expected)
            for role in phase:
                runs = [by_case["baseline"]] + [by_case[f"{role}-n{bn}"] for bn in BLOCKS]
                path = root / f"{role}-tuning.json"
                write_json(path, dict(role=f"attention_{role}", target_abi=abi,
                    target_config_sha256=target_config_digest(args.target_config),
                    shape_mnk=[M, PROJECTIONS[role[0]], H], output_n=H,
                    attention_context=runs[1]["attention_context"],
                    fixture="qwen2.5-1.5b-attention-synthetic", runs=runs))
                sweeps.append(path)

    table, manifest = root / "tuning-table.json", root / "triton-kernels.json"
    run([sys.executable, COMPILER / "tools/make_triton_tuning_table.py",
         "--target-config", args.target_config, "--output", table, "--manifest-output",
         manifest, *sweeps], root / "publish.log")
    profiles = json.loads(table.read_text(encoding="utf-8"))["profiles"]
    faster = [(candidate, profile["role"].removeprefix("attention_")) for profile in profiles
              for candidate in profile["candidates"] if candidate["cycles"] < profile["baseline_cycles"]]
    selection = "no faster measured candidate with matching TTIR"
    chosen = "baseline"
    if faster:
        candidate, role = min(faster, key=lambda pair: (score(pair[0]), roles.index(pair[1])))
        bn = candidate["block_n"]
        chosen = f"{role}-n{bn}"
        selection = f"attention_{role} BLOCK_N={bn} BLOCK_K=32"
    for name, entries in (("auto", list(descriptors.values())),
                          ("auto-reversed", list(reversed(descriptors.values())))):
        candidate_manifest, image = root / f"{name}.json", root / f"{name}.ftlpu"
        write_manifest(candidate_manifest, entries)
        log = root / f"{name}.log"
        run([args.compile, *common, "--triton-kernels", candidate_manifest,
             "--triton-tuning", table, "--output", image], log)
        if (selection not in log.read_text(encoding="utf-8")
                or hashlib.sha256(image.read_bytes()).hexdigest() != by_case[chosen]["image_sha256"]):
            raise AssertionError(f"{name}: expected the measured {chosen} image")
    write_json(root / "summary.json", dict(runs=records, selected_case=chosen,
        manifest_order_invariant=True, weights="deterministic synthetic",
        icu_compression=args.icu_compression,
        fixture="qwen2.5-1.5b-attention-synthetic"))


if __name__ == "__main__":
    main()
