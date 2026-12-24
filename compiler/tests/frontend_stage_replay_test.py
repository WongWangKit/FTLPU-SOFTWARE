"""Check a bound frontend Plan through separate C++ Tensor, Stream and Schedule invocations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ftlpu_frontend.pipeline import backend_arguments


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def artifacts(folder):
    tasks = json.loads((folder / "tasks.json").read_bytes())
    files = (folder / "inputs.txt").read_text().splitlines()
    if not tasks or not files:
        raise ValueError("expected device tasks and ordered physical inputs")
    return dict(tasks=tasks, images=[digest(folder / t["image"]) for t in tasks],
                physical=[digest(folder / p) for p in files], package=digest(folder / "model.ftlpum"))


def compile_tasks(compiler, settings, kernel, folder):
    folder.mkdir()
    cmd = [str(compiler), "--input-stage", "kernel", "--input", str(kernel),
           *backend_arguments(compiler, settings), "--require-resolved-handoffs"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    for name, flags in (
            ("plan", ["--emit-plan", "--output", "plan.mlir"]),
            ("replay", ["--input-plan", "plan.mlir", "--emit-device-tasks", "--verify-icu-issues",
                        "--device-task-inputs", "inputs.txt", "--output", "tasks.json"])):
        with (folder / "commands.jsonl").open("a", encoding="utf8") as record:
            print(json.dumps(dict(cwd=str(folder), argv=cmd + flags)), file=record)
        with (folder / (name + ".log")).open("wb") as log:
            subprocess.run(cmd + flags, check=True, cwd=folder, stdout=log, stderr=subprocess.STDOUT, env=env)
        if name == "plan" and digest(folder / "plan.mlir") != digest(kernel.parent / "backend.mlir"):
            raise ValueError("exported Plan differs from direct compilation with the same target settings")
    return dict(**artifacts(folder), bound_kernel=digest(kernel), plan=digest(folder / "plan.mlir"))


def replay(case, bundle, build, settings, evidence):
    """Use only compiler outputs for physical choices. Never launch a simulator."""
    suffix = ".exe" if os.name == "nt" else ""
    opt, compiler = (build / "compiler" / (stem + suffix) for stem in ("ftlpu_opt", "ftlpu-compile"))
    expected = json.loads((case / "compile.json").read_bytes())
    kernel, plan = bundle / "bound.kernel.mlir", bundle / "backend.mlir"
    identity = dict(target=digest(settings["target_config"]), opt=digest(opt), compiler=digest(compiler))
    if any(expected[k] != value for k, value in identity.items()):
        raise ValueError("different compiler or target")
    if digest(plan) != digest(case / "device/plan.mlir") or digest(plan) != digest(case / "bundle/backend.mlir"):
        raise ValueError("different Plan between frontend, archive and independent compilation")
    if "plan" in expected and (digest(plan) != expected["plan"]
                               or digest(case / "bundle/bound.kernel.mlir") != expected["bound_kernel"]):
        raise ValueError("changed original bound Kernel or Plan")
    original = artifacts(case / "device")
    if any(expected[k] != value for k, value in original.items()):
        raise ValueError("original package or inputs changed")
    evidence.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    checks = dict(**identity, plan=digest(plan), kernel=digest(kernel))
    # Textual IR can include large weight images. Keep commands and digests after comparison.
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)

        def run(name, tool, *args):
            cmd = [str(tool), *map(str, args), *backend_arguments(tool, settings)]
            with (evidence / "commands.jsonl").open("a", encoding="utf8") as record:
                print(json.dumps(dict(cwd=str(work), argv=cmd)), file=record)
            with (evidence / (name + ".log")).open("wb") as log:
                subprocess.run(cmd, cwd=work, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)

        source = plan
        for prev, stage in (("plan", "tensor"), ("tensor", "stream"), ("stream", "schedule")):
            extra = ["--kernel-input", kernel] if prev == "plan" else []
            dest = work / (stage + ".mlir")
            run(stage, opt, "--pipeline", f"ftlpu-{prev}-to-{stage}", "--input", source,
                "--output", dest, *extra)
            checks[stage] = digest(dest)
            source = dest
        run("emit", compiler, "--input-stage", "schedule", "--input", source, "--verify-icu-issues",
            "--emit-device-tasks", "--device-task-inputs", "inputs.txt", "--output", "tasks.json")
        actual = artifacts(work)
        for name, value in original.items():
            if actual[name] != value:
                raise ValueError(f"stage replay changed {name}")
        checks.update(actual, status="passed", execution="not_requested")
        (evidence / "replay.json").write_text(json.dumps(checks, indent=2), encoding="utf8")
        print(len(actual["physical"]), "ordered inputs, tasks and package identical", actual["package"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("case", "build-dir", "target-config", "evidence"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--bundle", type=Path, help="separate PT2 replay bundle with the same inputs")
    cli.add_argument("--mxm-execution", default="ws")
    cli.add_argument("--sxm-architecture", default="fifo")
    cli.add_argument("--icu-compression", default="raw-macro")
    args = cli.parse_args()
    options = dict(target_config=args.target_config.resolve(), mxm_execution=args.mxm_execution,
                   sxm_architecture=args.sxm_architecture, icu_compression=args.icu_compression)
    replay(args.case.resolve(), (args.bundle or args.case / "bundle").resolve(),
           args.build_dir.resolve(), options, args.evidence.resolve())
