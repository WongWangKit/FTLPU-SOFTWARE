"""Replay a selected model baseline with the supplied software build and target."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from importlib import metadata

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("case", choices=["deepseek", "wan", "minimax", "qwen", "qwen-resident", "glm", "glm-prefill", "glm-layout", "qwen-reference", "glm-import"])
p.add_argument("--source", type=Path, default=ROOT / "source" if (ROOT/"source/compiler").is_dir() else ROOT.parents[1])
p.add_argument("--build", type=Path)
p.add_argument("--runner-build", type=Path, help="Use a separately built runtime with the selected compiler")
p.add_argument("--target", type=Path)
p.add_argument("--weights", type=Path, default=ROOT / "weights/minimax-vae")
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
src = a.source.resolve()
is_max = a.case in ("wan", "minimax")
build = (a.build or ROOT / ("buildmax" if is_max else "build32")).resolve()
runtime_build = a.runner_build.resolve() if a.runner_build else build
target = (a.target or ROOT / "hardware/config" / ("ftlpu-max.json" if is_max else "ftlpu-lpu32.json")).resolve()
out = a.output.resolve()
out.mkdir(parents=True, exist_ok=False)
tests = src / "compiler/tests"
def exe(area, name):
    return (runtime_build if area == "runtime" else build) / area / (name + (".exe" if os.name == "nt" else ""))
def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
opt = exe("compiler", "ftlpu_opt")
cc = exe("compiler", "ftlpu-compile")
runner = exe("runtime", "compiled_stage_file_runner")
cases = {
    "deepseek": ("csa2_compiler_test", ["--compile", cc, "--opt", opt, "--runner", exe("runtime", "csa2_indexer_radix_test"), "--output", out/"case", "--candidates", 1024]),
    "glm": ("glm4_decode_core_test", ["--build-dir", build, "--target-config", target, "--output-dir", out/"case"]),
    "glm-prefill": ("glm4_prefill_attention_test", ["--build-dir", build, "--target-config", target, "--output-dir", out/"case", "--synthetic", "--strategy", "dense", "--export-context"]),
    "qwen": ("qwen3_5_compiled_decoder_layer_test", ["--compile", cc, "--runner", runner, "--output-dir", out/"case"]),
    "qwen-resident": ("qwen3_5_resident_decoder_layer_test", ["--opt", opt, "--compile", cc, "--runner", runner, "--target-config", target, "--output-dir", out/"case"]),
    "wan": ("wan_gelu_chain_runtime_test", ["--case", "tail", "--build", build, "--target", target, "--out", out/"case"]),
    "minimax": ("minimax_h3_video_vae_test", ["input", "--grid", 2, 1, 3, "--seed", 20261130, "--weights", a.weights.resolve(), "--build", build, "--target", target, "--out", out/"case"]),
    "glm-layout": ("glm4_decoder_layout_test", ["--tool", opt, "--target-config", target, "--output-dir", out/"case"]),
    "qwen-reference": ("qwen3_5_gated_deltanet_reference_test", []),
    "glm-import": ("glm4_decoder_importer_test", []),
}
name, args = cases[a.case]
if a.runner_build and a.case not in ("qwen", "deepseek"):
    p.error("--runner-build applies to the Qwen staged decoder and CSA2 tests")
command = list(map(str, [sys.executable, tests/(name+".py"), *args]))
env = dict(os.environ)
env["PYTHONPATH"] = os.pathsep.join(map(str, [src/"compiler/tools", tests, src/"tools", env.get("PYTHONPATH", "")]))
env["PYTHONDONTWRITEBYTECODE"] = "1"
env.pop("PYTHONOPTIMIZE", None)
start = time.monotonic()
with (out/"execution.log").open("wb") as log:
    status = subprocess.run(command, cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
files = [tests/(name+".py")]
if a.case not in ("qwen-reference", "glm-import"):
    files += [target, build/"CMakeCache.txt", runtime_build/"CMakeCache.txt", cc, opt, runner, exe("compiler","ftlpu-graph-compile"), exe("compiler","ftlpu-translate"), exe("runtime","csa2_indexer_radix_test"), exe("runtime","ftlpu_icu_program_export")]
if a.case == "minimax":
    files += [a.weights/k for k in ("provenance.json","model.safetensors","config.json")]
record = dict(case=a.case, command=command, cwd=str(src), python=sys.version, exit_code=status,
              elapsed_seconds=round(time.monotonic()-start,2), hashes={str(f):sha(f) for f in files if f.is_file()})
record["pythonpath"] = env["PYTHONPATH"]
record["packages"] = {}
for package in ("numpy", "torch"):
    try:
        record["packages"][package] = metadata.version(package)
    except metadata.PackageNotFoundError:
        pass
record["outputs"] = {str(f.relative_to(out)): sha(f) for f in sorted((out/"case").glob("*"))
                     if f.is_file() and (f.name in ("summary.json","validation.json","output.f32.bin","golden.f32.bin")
                                         or (f.name.startswith("actual.") and f.suffix == ".bin"))}
(out/"run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
print(a.case, status, out, flush=True)
sys.exit(status)
