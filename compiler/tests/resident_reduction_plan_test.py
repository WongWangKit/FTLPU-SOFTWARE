"""Replay an existing MAX FIFO attention or decoder output Kernel.

Use a 320-token rotary attention Kernel with 128 lanes per head, or the
16-frame decoder output Kernel. The Kernel's logical inputs must be accessible.
Pass the original single-head gather Plan with --legacy-plan to test replay.
"""
import argparse
from pathlib import Path
import re
import subprocess


def check(plan, case):
    reduction = [line for line in plan.splitlines()
                 if 'contract = "gather_fp32_reduction_rows"' in line or
                 'contract = "read_serial_identity"' in line]
    if case == "decoder":
        assert all('kind = "copy"' in line and 'contract = "gather_fp32_reduction_rows"' in line
                   for line in reduction)
        full = [line for line in reduction if "tensor<320x320xf32>" in line]
        assert len(full) == 24
        return full[:1]
    heads = 1 if case == "head" else 56
    expected = {(str(i), op) for i in range(heads) for op in ("k0.max", "block0.sum")}
    assert len(reduction) == len(expected)
    for line in reduction:
        match = re.search(r'consumer = "[^"]+\.h(\d+)\.q0\.softmax\.q0\.(k0\.max|block0\.sum)"', line)
        assert match and match.groups() in expected, line
        expected.remove(match.groups())
        assert 'input = 0 : i64, kind = "direct_read"' in line
        assert 'contract = "read_serial_identity"' in line and 'tensor<320x320xf32>' in line
        assert 'kind = "element_runs", runs = array<i64: 0, 0, 102400, 1>' in line
    assert not expected
    return reduction[:2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--case", choices=("head", "projected", "decoder"), required=True)
    parser.add_argument("--legacy-plan", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New directory for all test artifacts")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    original = args.kernel.read_text(encoding="utf-8")
    cmd = [str(args.compile.resolve()), "--input-stage", "kernel", "--input", "kernel.mlir",
           "--target-config", str(args.target_config.resolve()), "--icu-compression", "raw-macro",
           "--sxm-architecture", "fifo", "--mxm-execution", "ws", "--require-resolved-handoffs"]

    def prepare(label):
        work = root / label
        work.mkdir()
        body, count = re.subn(r'ftlpu.artifact_directory = "[^"]+"',
                              f'ftlpu.artifact_directory = "{work.as_posix()}"', original)
        assert count == 1
        (work / "kernel.mlir").write_bytes(body.encode())
        return work

    def replay(work, text, error=None):
        (work / "input.mlir").write_bytes(text.encode())
        result = subprocess.run(cmd + ["--input-plan", "input.mlir", "--emit-device-tasks",
                                       "--verify-icu-issues", "--device-task-inputs", "inputs.txt",
                                       "--output", "tasks.json"], cwd=work, capture_output=True,
                                text=True, errors="replace")
        files = [work / name for name in ("tasks.json", "task0.ftlpu", "model.ftlpum")]
        if error is None:
            assert result.returncode == 0 and all(p.is_file() for p in files), result.stderr[-1000:]
        else:
            assert result.returncode == 1 and error in result.stderr, result.stderr[-1000:]
            assert not any(p.exists() for p in files)

    work = prepare("current")
    subprocess.run(cmd + ["--emit-plan", "--output", "plan.mlir"], cwd=work, check=True)
    plan = (work / "plan.mlir").read_text(encoding="utf-8")
    lines = check(plan, args.case)
    replay(work, plan)
    for i, line in enumerate(lines):
        assert plan.count(line) == 1
        if args.case == "decoder":
            # Full physical words also occur in padded LayerNorm reductions.
            bad = line.replace('kind = "copy"', 'kind = "direct_read"')
            bad = bad.replace("gather_fp32_reduction_rows", "read_serial_identity")
            replay(prepare("ineligible"), plan.replace(line, bad), "invalid saved tile operand")
            continue
        bad = line.replace("read_serial_identity", "read_fp32_matrix")
        replay(prepare(f"role{i}"), plan.replace(line, bad), "missing or unexpected reader layout constraint")
        bad = line.replace("0, 0, 102400, 1", "0, 51200, 51200, 1, 51200, 0, 51200, 1")
        replay(prepare(f"order{i}"), plan.replace(line, bad), "Plan changes relative elements")

    if args.legacy_plan:
        legacy = args.legacy_plan.read_text(encoding="utf-8")
        assert args.case == "head" and legacy.count('contract = "gather_fp32_reduction_rows"') == 2
        replay(prepare("legacy"), legacy)


if __name__ == "__main__":
    main()
