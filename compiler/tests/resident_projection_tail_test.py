"""Check the independent W2 tail of the H3 S320 W8 MAX FIFO FFN.

Use the full Kernel with absolute logical inputs. Pass a pre-pairing compiler
to check compatibility of the original two independent K reductions as well.
"""
import argparse
from pathlib import Path
import re
import subprocess


MARKER = "ftlpu.plan.independent_activation_sides"


def runs(line, elements):
    assert f'elements = {elements} : i64, kind = "element_runs"' in line
    values = re.search(r"runs = array<i64: ([\d, ]+)>", line)
    numbers = list(map(int, values[1].split(",")))
    assert len(numbers) == 320 * 4
    return [tuple(numbers[i:i + 4]) for i in range(0, len(numbers), 4)]


def check(plan):
    assert plan.count(MARKER) == 1
    lines = plan.splitlines()
    producers = set()
    for k in (0, 1920):
        name = f"ffn.w2.kpage0.columns5120.kpage{k}.page0"
        inputs = [line for line in lines if f'consumer = "{name}", input = 0 ' in line]
        assert len(inputs) == 12
        blocks = set()
        for line in inputs:
            assert 'kind = "direct_read"' in line and 'contract = "read_projection_words"' in line
            assert "tensor<160x640xbf16>" in line
            producers.add(re.search(r'handoff"\((%\d+)\)', line)[1])
            rows = runs(line, 320 * 3840)
            col = rows[0][0]
            blocks.add(col)
            for r, record in enumerate(rows):
                source = (r % 160) * 640 + (r // 160) * 320
                assert record == (r * 3840 + col, source, 320, 1)
            if k == 0 and col == 1920:
                west = line
        assert blocks == set(range(0, 3840, 320))
    assert len(producers) == 24
    sums = [line for line in lines if 'consumer = "ffn.w2.kpage3840.sum5120"' in line]
    assert len(sums) == 2 and len({re.search(r'handoff"\((%\d+)\)', x)[1] for x in sums}) == 1
    for i in range(2):
        line, = [x for x in sums if f"input = {i} :" in x]
        assert "tensor<320x640xf32>" in line
        for r, record in enumerate(runs(line, 320 * 256)):
            assert record == (r * 256, r * 640 + i * 320, 256, 1)
    return west


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compile", "kernel", "target-config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--legacy-compile", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    kernel, changed = re.subn(r'ftlpu.artifact_directory = "[^"]+"',
                              f'ftlpu.artifact_directory = "{out.as_posix()}"',
                              args.kernel.read_text(encoding="utf-8"))
    assert changed == 1
    (out / "kernel.mlir").write_bytes(kernel.encode())
    common = ["--input-stage", "kernel", "--input", "kernel.mlir",
              "--target-config", str(args.target_config.resolve()),
              "--icu-compression", "raw-macro", "--sxm-architecture", "fifo",
              "--mxm-execution", "ws", "--require-resolved-handoffs"]

    def run(compiler, flags, label, reject=None):
        result = subprocess.run([str(compiler.resolve()), *common, *flags], cwd=out,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out / (label + ".log")).write_bytes(result.stdout)
        if reject:
            assert result.returncode == 1 and reject.encode() in result.stdout, label
            for f in ("tasks.json", "model.ftlpum", "task0.ftlpu"):
                assert not (out / f).exists(), label
        else:
            result.check_returncode()

    def generate(compiler, label):
        run(compiler, ["--emit-plan", "--output", label + ".mlir"], label)
        return (out / (label + ".mlir")).read_text(encoding="utf-8")

    def replay(label, diagnostic=None):
        run(args.compile, ["--input-plan", label + ".mlir", "--emit-device-tasks",
                           "--verify-icu-issues", "--device-task-inputs", "inputs.txt",
                           "--output", "tasks.json"], label + "-replay", diagnostic)

    plan = generate(args.compile, "current")
    west = check(plan)
    staged = west.replace('kind = "direct_read"', 'kind = "copy"').replace(
        "read_projection_words", "gather_projection_activation_words")
    shifted = west.replace("1920, 0, 320, 1,", "1920, 1, 320, 1,", 1)
    for label, bad, diagnostic in (
        ("mistyped", plan.replace(MARKER, MARKER + " = true"), "invalid split activation selection"),
        ("staged", plan.replace(west, staged), "split activation requires a direct projection word per source"),
        ("wrong-west", plan.replace(west, shifted), "Plan changes relative elements"),
    ):
        assert bad != plan
        (out / (label + ".mlir")).write_bytes(bad.encode())
        replay(label, diagnostic)
    if args.legacy_compile:
        legacy = generate(args.legacy_compile, "legacy")
        assert MARKER not in legacy
        replay("legacy")
    else:
        replay("current")


if __name__ == "__main__":
    main()
