"""Reject incompatible projection policies when replaying a real W8 Attention Plan."""
import argparse
from pathlib import Path
import subprocess
import tempfile


def check(opts, root):
    key = "ftlpu.plan.projection_paging"
    value = f'{key} = "bandwidth"'
    older = opts.legacy_plan.read_text(encoding="utf-8")
    current = opts.plan.read_text(encoding="utf-8")
    if key in older or current.count(value) != 1:
        raise AssertionError("expected the original Plan and a bandwidth Plan")
    stagger = "ftlpu.plan.stagger_page_receivers"
    if current.count(stagger) > 1:
        raise AssertionError("repeated independent weight receiver policy")
    slots = "ftlpu.plan.head_slot_priority"
    if current.count(slots) > 1 or (slots in current and stagger not in current):
        raise AssertionError("head priority needs independent receivers")
    if current.replace(value + ", ", "").replace(stagger + ", ", "").replace(slots + ", ", "") != older:
        raise AssertionError("paging scope unexpectedly changed the symbolic bindings")

    def reject(case, source, expected, override=None):
        folder = root / case
        folder.mkdir()
        plan = folder / "input.mlir"
        plan.write_text(source, encoding="utf-8")
        cmd = [opts.compile, "--input-stage", "kernel", "--input", opts.input,
               "--input-plan", plan, "--target-config", opts.target_config,
               "--sxm-architecture", "fifo", "--mxm-execution", "ws",
               "--icu-compression", "raw-macro", "--require-resolved-handoffs",
               "--verify-icu-issues", "--emit-device-tasks",
               "--device-task-inputs", "inputs.txt", "--output", "tasks.json"]
        if override:
            cmd.extend(["--projection-paging", override])
        proc = subprocess.run(cmd, cwd=folder, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace")
        if not proc.returncode or expected not in proc.stdout or (folder / "tasks.json").exists():
            raise AssertionError(f"{case} expected {expected!r}, got {proc.stdout[-1200:]}")
        print(case, expected, flush=True)

    mismatch = "projection paging policy mismatch"
    invalid = "invalid Plan projection paging policy"
    reject("old-request-new", older, mismatch, "bandwidth")
    reject("new-request-capacity", current, mismatch, "capacity")
    reject("new-request-local", current, mismatch, "bandwidth-local")
    reject("bad-type", current.replace(value, f"{key} = true"), invalid)
    reject("bad-policy", current.replace(value, f'{key} = "unknown"'), invalid)
    if stagger in current:
        diagnostic = "invalid independent weight receiver policy"
        reject("non-unit-receivers", current.replace(stagger, stagger + " = true"), diagnostic)
        reject("ineligible-receivers", current.replace(value, f'{key} = "bandwidth-local"'), diagnostic)
    if slots in current:
        diagnostic = "invalid projection head slot priority"
        reject("non-unit-slots", current.replace(slots, slots + " = true"), diagnostic)
        reject("slots-without-receivers", current.replace(stagger + ", ", ""), diagnostic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compile", "input", "plan", "legacy-plan", "target-config"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for k, path in vars(args).items():
        setattr(args, k, path.resolve(strict=True))
    with tempfile.TemporaryDirectory(prefix="projection-replay-") as directory:
        check(args, Path(directory))
