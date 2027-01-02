"""Replay the two direct-Kernel controls for H3 S320 without a second weight export.

The frozen archive holds four small vector graphs, their pre-fusion Plans,
and launch digests. It has no weights or activations. Use the same six
packages from h3_block_compile.py as the basis for the projections.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

from h3_block_link import STAGES, load, prepare, require, sha

FIXTURE = "248263f17ea0684973d801e16c36a8ee2e7ea268dde71a6955bc116f67406cec"


def run(a):
    require(sha(a.archive) == FIXTURE, "frozen vector archive changed")
    require(not a.out.exists(), "choose a fresh location")
    compiler = a.build / "compiler" / ("ftlpu-compile.exe" if os.name == "nt" else "ftlpu-compile")
    spec = "initial" if a.unfused else "fused"
    with tarfile.open(a.archive) as frozen:

        def read(name):
            return frozen.extractfile(name).read()

        expected = json.loads(read(spec + ".json"))
        require([s["name"] for s in expected["parts"]] == STAGES, "unexpected stage ordering")
        for entry in expected["parts"]:
            name = entry["name"]
            require(entry["target"] == sha(a.target), "wrong hardware")
            root = a.out / name
            folder = root / "device"
            folder.mkdir(parents=True)
            if name in ("attention", "ffn"):
                projection = a.compiled / name
                for path in ("compile.json", "edges.json"):
                    shutil.copyfile(projection / path, root / path)
                for path in (
                    "plan.mlir",
                    "tasks.json",
                    "graph_plan.json",
                    "inputs.txt",
                    "model.ftlpum",
                    "task0.ftlpu",
                ):
                    src = projection / "device" / path
                    # inputs.txt refers to the original weights by absolute path.
                    try:
                        os.link(src, folder / path)
                    except OSError:
                        shutil.copyfile(src, folder / path)
                continue
            graph = read(name + "/kernel.mlir.in").decode()
            graph = graph.replace("$DEVICE", folder.as_posix()).replace("$FIXTURE", a.fixture.as_posix())
            kernel = folder / "kernel.mlir"
            kernel.write_text(graph, encoding="utf8", newline="\n")
            (root / "edges.json").write_bytes(read(name + "/edges.json"))
            cmd = [
                str(compiler),
                "--input-stage",
                "kernel",
                "--input",
                str(kernel),
                "--target-config",
                str(a.target),
                "--icu-compression",
                "raw-macro",
                "--sxm-architecture",
                "fifo",
                "--mxm-execution",
                "ws",
                "--projection-paging",
                "bandwidth",
                "--require-resolved-handoffs",
            ]

            def compile_one(step, options):
                with (root / (step + ".log")).open("wb") as log:
                    subprocess.run(
                        cmd + options, cwd=folder, check=True, stdout=log, stderr=subprocess.STDOUT
                    )

            plan = folder / "plan.mlir"
            if a.unfused:
                plan.write_bytes(read(name + "/unfused.mlir"))
            else:
                compile_one("plan", ["--emit-plan", "--output", "plan.mlir"])
            require(sha(plan) == entry["plan"], f"unexpected {name} policy")
            compile_one(
                "package",
                [
                    "--input-plan",
                    "plan.mlir",
                    "--emit-device-tasks",
                    "--verify-icu-issues",
                    "--device-task-inputs",
                    "inputs.txt",
                    "--output",
                    "tasks.json",
                ],
            )
            compiled = load(folder / "graph_plan.json")
            record = dict(
                package=sha(folder / "model.ftlpum"),
                compiler=sha(compiler),
                target=sha(a.target),
                kernel=sha(kernel),
                plan=sha(plan),
                nodes=len(compiled["nodes"]),
                sources=len(compiled["input_sources"]),
                edges=load(root / "edges.json"),
            )
            (root / "compile.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
            print(name, record["package"], flush=True)
    prepare(a.out, None)
    require(load(a.out / "launch.json")["sources"] == expected["sources"], "control package or file mismatch")
    if a.bundle:
        prepare(a.out, a.bundle)
    print(spec, "all input files, tasks, package and graph digests verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "compiled", "fixture", "out", "build", "target"):
        cli.add_argument("--" + key, type=lambda v: Path(v).resolve(), required=True)
    cli.add_argument("--bundle", type=Path)
    cli.add_argument("--unfused", action="store_true")
    run(cli.parse_args())
