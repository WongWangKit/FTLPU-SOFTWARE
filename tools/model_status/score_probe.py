"""Small BF16 QK transpose products. No softmax, selection, cache or model weights."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"compiler/tests"))
sys.path.insert(0, str(ROOT/"tools"))
from native_projection_device_test import run_case
import model_evidence as proof
import run_model_tests as runner


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build-dir", type=Path, required=True)
    cli.add_argument("--target-config", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--shape", nargs=3, type=int, required=True)
    args = cli.parse_args()
    m, k, n = args.shape
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    tools = SimpleNamespace(target_config=args.target_config,
                            compile=runner.executable(args.build_dir,"Release","compile"),
                            runner=runner.executable(args.build_dir,"Release","stage"))
    # run_case constructs the exact CPU reference and verifies direct CModel output.
    run_case(tools, out, m, k, n, "transpose", "f32")
    env = {k:v for k,v in os.environ.items() if not k.startswith("FTLPU_")}
    env["FTLPU_FILE_RUNNER_MODEL_SESSION"]="1"
    replay = subprocess.run([tools.runner, out/"projection.ftlpu", out/"inputs.txt",
                             out/"actual", out/"runtime.pipeline.csv"], env=env,
                            check=True, text=True, stdout=subprocess.PIPE)
    print(replay.stdout, flush=True)
    proof.require("sxm_architecture=fifo" in replay.stdout.split(), "回放未确认 FIFO 架构")
    proof.require("host_operations=0" in replay.stdout.split(), "回放包含主机运算或缺统计")
    expected = (out/f"transpose-direct-{k}-{n}-None.0.bin").read_bytes()
    proof.require(len(expected) == m*n*4 and (out/"actual.0.bin").read_bytes() == expected,
                  "回放结果与已核验的直接执行不同")
    subprocess.run([runner.executable(args.build_dir,"Release","export"), out/"actual.runtime.ftlpu",
                    out/"runtime_icu_programs", "--compute-imem-segments",
                    "--pre-execution-dir", out/"actual.pre_execution"], check=True)
    runner.write_json(out/"summary.json", dict(shape=args.shape, exact_fp32=m*n, host_operations=0,
                                              target_hash=runner.digest(args.target_config)))


if __name__ == "__main__":
    main()
