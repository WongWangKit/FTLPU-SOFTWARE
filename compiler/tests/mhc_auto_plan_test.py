"""Replay a verified mHC auto-selection fixture, including invalid saved policies.

This is a compiler regression. No model computation happens here. The original
raw-macro program and its independently checked numerical results stay intact.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compiler", "source-dir", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    source = args.source_dir.resolve()
    output = args.output_dir.resolve()
    target = source / "target_config.json"
    compiler = args.compiler.resolve()
    summary = json.loads((source / "summary.json").read_bytes())
    check(summary["status"] == "passed" and summary["expect_native"] and
          not summary["resident_vxm"] and summary["sxm_architecture"] == "fifo",
          "Need a passed FIFO mHC fixture run with --expect-native")
    for key, path in (("target", target), ("compiler", compiler), ("kernel", source / "kernel.mlir")):
        check(digest(path) == summary["signatures"][key], f"Fixture {key} changed")
    program_hash = json.loads((source / "prepared.json").read_bytes())["program"]
    check(program_hash == digest(source / "program.ftlpu"), "Fixture program changed")

    policies = {"vxm_output_each": "VXM repeat output policy changed",
                "vxm_rne_boundaries": "resident BF16 rounding changed"}
    kernel = (source / "kernel.mlir").read_text(encoding="utf8")
    check(all("ftlpu." + name not in kernel for name in policies), "Forced Kernel policy")
    # Keep the logical input bindings. Route all new compiler outputs elsewhere.
    kernel, count = re.subn(r'ftlpu\.artifact_directory\s*=\s*"[^"]+"',
                            lambda _: 'ftlpu.artifact_directory="' + output.as_posix() + '"', kernel)
    check(count == 1, "Expected one artifact directory")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "kernel.mlir"
    path.write_text(kernel, encoding="utf8")
    common = [compiler, "--input", path, "--input-stage", "kernel",
              "--target-config", target, "--icu-compression", "raw-macro"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    commands = []

    def run(name, flags, artifact, error=None):
        log = output / (name + ".log")
        command = [str(x) for x in [*common, *flags, "--output", artifact]]
        with log.open("wb") as f:
            rc = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, cwd=output, env=env).returncode
        commands.append(dict(name=name, args=command, exit_code=rc))
        if error is None:
            check(rc == 0 and artifact.is_file(), f"Compilation failed, see {log}")
        else:
            check(rc != 0 and not artifact.exists() and error in log.read_text(encoding="utf8", errors="replace"),
                  f"Expected rejection for {name}, see {log}")

    saved = output / "saved.mlir"
    run("plan", ["--emit-plan"], saved)
    text = saved.read_text(encoding="utf8")
    for name in policies:
        check(text.count("ftlpu.plan." + name) == 1, f"Missing or duplicated {name}")
    replay = output / "replay.ftlpu"
    run("replay", ["--input-plan", saved], replay)
    check(digest(replay) == program_hash, "Replay differs from the executed program")
    for name, reason in policies.items():
        bad = output / ("missing_" + name + ".mlir")
        edited, count = re.subn(r'ftlpu\.plan\.' + name + r'\s*,\s*', '', text)
        check(count == 1, f"Cannot remove {name}")
        bad.write_text(edited, encoding="utf8")
        run(name, ["--input-plan", bad], output / (name + ".ftlpu"), reason)
    result = dict(status="passed", source=str(source), program_sha256=program_hash, commands=commands)
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("mHC automatic Plan replay passed", program_hash)


if __name__ == "__main__":
    main()
