"""Inspect the six-package column contracts in a device launch directory.

The C++ runner checks all physical writes in --verify-resident mode. No
program or diagnostic download is executed by this regression.
"""
import argparse
from pathlib import Path
import json
import os
import re
import subprocess

STAGES = ("msa", "attention", "res1", "mlp", "ffn", "res2")


def verify(root, runner, out):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_WEIGHT_DDR_LAYOUT="AUTO", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo")
    out.mkdir(parents=True)
    reports = {}
    lines = {k: (root / k / "launch.txt").read_text().splitlines() for k in STAGES}

    inputs = [v for v in lines["res1"] if v.startswith("@sram-input:")]
    expected = ["18", "18", "1", "2", "2", "0"] if inputs else list("111220")
    if inputs and len(inputs) != 17:
        raise AssertionError("incomplete hidden input retention")

    def check(name, stage="", producer=None, edit=None, diagnosis=""):
        args = [str(runner), "--verify-resident"]
        for s in STAGES:
            file = root / s / "launch.txt"
            if stage == s:
                current = lines[s].copy()
                prefix = "@sram-input:" if producer == "input" else f"@sram-columns:{producer}:0:"
                i = next(i for i, v in enumerate(current) if v.startswith(prefix))
                current[i] = edit(current[i])
                if current[i] == lines[s][i]:
                    raise AssertionError(f"unchanged negative test {name}")
                file = out / (name + ".txt")
                file.write_text("\n".join(current) + "\n", encoding="utf8")
            args.extend([str(root / s / "model.ftlpum"), str(file), str(out / (name + ".unused"))])
        result = subprocess.run(args, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        text = result.stdout.decode(errors="replace")
        (out / (name + ".log")).write_bytes(result.stdout)
        accepted = re.findall(r"verified resident placement (\d+) live=(\d+)", text)
        if list(out.glob(name + ".unused/**/output*.bin")) or "completed task" in text:
            raise AssertionError("preflight executed the model")
        if diagnosis:
            if result.returncode == 0 or diagnosis not in text or len(accepted) == len(STAGES):
                raise AssertionError(f"expected {name}: {diagnosis}: {text[-320:]}")
        elif (result.returncode or accepted != list(zip("012345", expected)) or
              text.count("resident_input input") != len(inputs) or
              text.count("resident_columns input") != 176):
            raise AssertionError(text[-500:])
        reports[name] = {"status": result.returncode, "diagnosis": diagnosis, "accepted": len(accepted)}
        print(name, result.returncode, len(accepted), flush=True)

    check("valid")
    check("future", "attention", 0, lambda t: t.replace("columns:0:", "columns:1:"), "invalid resident producer")
    check("output", "attention", 0, lambda t: t.replace("columns:0:0:", "columns:0:1:"), "invalid resident producer")
    check("misaligned", "attention", 0, lambda t: t.rsplit(":", 1)[0] + ":7", "invalid resident column extent")
    check("row", "res2", 4, lambda t: ":".join(t.split(":")[:3] + ["320", t.split(":")[-1]]),
          "invalid resident column extent")
    check("wrong_skip", "res2", 2, lambda t: t.replace("columns:2:", "columns:4:"),
          "resident input selects absent hemisphere")
    check("wrong_word", "res1", 1,
          lambda t: t.rsplit(":", 1)[0] + ":" + str((int(t.split(":")[-1]) + 640) % 5120),
          "resident input address mismatch")
    if inputs:
        check("skip_future", "res1", "input", lambda t: t.replace("input:0:", "input:2:"),
              "invalid retained producer")
        check("skip_mask", "res1", "input", lambda t: t[:-1] + "0", "invalid retained producer")
        check("skip_index", "res1", "input", lambda t: "@sram-input:0:4294967295:2",
              "missing external input for retention")
        check("skip_overlap", "res1", "input", lambda t: inputs[1], "resident input address mismatch")
        check("skip_side", "res1", "input", lambda t: t[:-1] + "1", "resident column overwritten")
    (out / "resident.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--launch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    verify(a.launch.resolve(), a.runner.resolve(), a.out.resolve())
