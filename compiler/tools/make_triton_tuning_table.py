"""Publish verified CModel sweeps as an FTLPU Triton tuning table."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def target_config_digest(path):
    return sha256(path.read_bytes().replace(b"\r", b"")).hexdigest()


def score(candidate):
    return (candidate["cycles"], candidate["image_bytes"], candidate["mem_reads"],
            candidate["accumulator_rows"], candidate.get("block_m", 0),
            candidate["block_n"], candidate["block_k"],
            candidate.get("loop_order", ""), candidate.get("reuse_weights", False))


def profile_key(profile):
    return (profile["role"], tuple(profile["shape_mnk"]), profile.get("output_n", 0),
            profile.get("ffn_schedule", ""), profile.get("attention_context", ""),
            profile.get("backend", ""))


def read_sweep(path):
    sweep = json.loads(path.read_text(encoding="utf-8"))
    role = sweep["role"]
    attention = role in ("attention_q", "attention_k", "attention_v", "attention_qkv")
    if role not in ("linear", "ffn_gate_up") and not attention:
        raise ValueError(f"{path}: unsupported role {role}")
    linear = role == "linear"
    cycle_key = "last_mem_write_issue_end" if linear else "invocation_cycles"
    baseline, *runs = sweep["runs"]
    if baseline["case"] != ("native" if linear else "baseline") or not runs:
        raise ValueError(f"{path}: expected a native baseline and measured candidates")
    profile = dict(role=role, shape_mnk=sweep["shape_mnk"], baseline_cycles=baseline[cycle_key],
                   candidates=[])
    if "backend" in sweep:
        if attention or sweep["backend"] != "nmx2":
            raise ValueError(f"{path}: unsupported projection backend")
        profile["backend"] = sweep["backend"]
    if role == "ffn_gate_up":
        profile.update(output_n=sweep["output_n"], ffn_schedule=sweep["ffn_schedule"])
    if attention:
        profile.update(output_n=sweep["output_n"], attention_context=sweep["attention_context"])

    kernel_files = set()
    for run in runs:
        if (linear and not run["bit_exact"]) or (not linear and run["mismatches_from_baseline"] != 0):
            raise ValueError(f"{path}: failed correctness check for {run['case']}")
        tile = run["tile"] if linear else dict(block_n=run["block_n"], block_k=32)
        bm, bn, bk = tile.get("block_m"), tile["block_n"], tile["block_k"]
        candidate = dict(block_n=bn, block_k=bk, cycles=run[cycle_key],
                         image_bytes=run["instruction_image_bytes"], mem_reads=run["mem_read_issues"],
                         accumulator_rows=run.get("accumulator_rows_per_mxm", 0))
        if bm is not None:
            candidate.update(block_m=bm, loop_order=tile["order"], reuse_weights=tile["reuse_weights"])
        profile["candidates"].append(candidate)
        kernel_files.add(path.parent / (f"m{bm}-n{bn}-k{bk}/manifest.json" if linear else
                                       f"{run['case']}/triton-kernels.json"))
    profile["candidates"].sort(key=score)
    return sweep, profile, kernel_files


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-table", type=Path,
                        help="preserve existing profiles and replace only those remeasured")
    parser.add_argument("--manifest-output", type=Path,
                        help="also combine the verified TTIR descriptors for these benchmark inputs")
    parser.add_argument("sweeps", type=Path, nargs="+", metavar="TUNING_JSON")
    args = parser.parse_args()
    digest = target_config_digest(args.target_config)
    profiles = {}
    kernel_files = set()
    target_abi = None
    rope_profiles = []
    moe_profiles = []
    for path in args.sweeps:
        sweep, profile, files = read_sweep(path)
        target_abi = target_abi or sweep["target_abi"]
        if sweep["target_abi"] != target_abi or sweep["target_config_sha256"] != digest:
            raise ValueError(f"{path}: measurement target does not match --target-config")
        key = profile_key(profile)
        if key in profiles:
            raise ValueError(f"{path}: duplicate workload profile {key}")
        profiles[key] = profile
        kernel_files.update(files)
        best = profile["candidates"][0]
        print(f"{profile['role']} {profile['shape_mnk']}: {len(profile['candidates'])} candidates, "
              f"{profile['baseline_cycles']} -> {min(profile['baseline_cycles'], best['cycles'])} cycles")

    if args.base_table:
        base = json.loads(args.base_table.read_text(encoding="utf-8"))
        if (base["format"] != "ftlpu.triton-tuning.v1" or base["schedule_revision"] != 1
                or base["target_abi"] != target_abi or base["target_config_sha256"] != digest):
            raise ValueError("--base-table does not match the measurement target or schedule revision")
        for profile in base["profiles"]:
            profiles.setdefault(profile_key(profile), profile)
        rope_profiles = base.get("rope_profiles", [])
        moe_profiles = base.get("moe_profiles", [])

    manifest = None
    if args.manifest_output:
        kernels = {}
        for path in sorted(kernel_files):
            for entry in json.loads(path.read_text(encoding="utf-8"))["kernels"]:
                kernels[json.dumps(entry, sort_keys=True)] = entry
        manifest = dict(format="ftlpu.triton-kernels.v1", kernels=[kernels[k] for k in sorted(kernels)])
    table = dict(format="ftlpu.triton-tuning.v1", schedule_revision=1, target_abi=target_abi,
                 target_config_sha256=digest, profiles=[profiles[k] for k in sorted(profiles)])
    if rope_profiles:
        table["rope_profiles"] = rope_profiles
    if moe_profiles:
        table["moe_profiles"] = moe_profiles
    write_json(args.output, table)
    if args.manifest_output:
        write_json(args.manifest_output, manifest)


if __name__ == "__main__":
    main()
