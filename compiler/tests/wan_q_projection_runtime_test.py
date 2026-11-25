"""Run one official Wan Q GEMM through graph lowering, raw macro and ModelSession."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


def runtime_metrics(directory):
    counters = dict(re.findall(r"\b([a-z_]+)=(\d+)\b",
                               (directory / "compiled_stage_file_runner.log").read_text()))
    metrics = {key: int(counters[key]) for key in (
        "cycles", "host_operations", "weight_page_runtime_wait_cycles",
        "weight_page_prefetches", "weight_page_prefetch_bytes", "execution_epochs")}
    for key in ("ddr_peak_bytes_per_second", "lpu_clock_hz", "imem_reload_cycles", "imem_reload_count"):
        if key in counters:
            metrics[key] = int(counters[key])
    labels = {"C2C.HostInput": "input_cycles", "Session.Invocation": "invocation_cycles",
              "C2C.HostOutput": "diagnostic_readback_cycles"}
    with (directory / "runtime.pipeline.csv").open(newline="") as trace:
        end = 0
        for event in csv.DictReader(trace):
            stop = int(event["end"])
            end = max(end, stop)
            label = labels.get(event["resource"])
            if label:
                metrics[label] = metrics.get(label, 0) + stop - int(event["start"])
            if event["resource"] == "Session.Invocation":
                metrics["output_ready_cycle"] = max(metrics.get("output_ready_cycle", 0), stop)
    metrics["total_cycles_including_readback"] = end
    return metrics


def main():
    root = Path(__file__).resolve().parents[2]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", type=Path, default=root/"build-max")
    cli.add_argument("--target", type=Path, default=root.parent/"FTLPU-CMODEL/config/ftlpu-max.json")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--inputs", type=Path, help="prepared fixture directory (defaults to --out)")
    cli.add_argument("--row-first", action="store_true", help="force the token-row-first comparison schedule")
    args = cli.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = (args.inputs or out).resolve()
    meta = json.loads((inputs/"inputs.json").read_text())
    m, k, n = meta["shape"]
    constants = [dict(shape=[m,k], dtype="bf16", file=str(inputs/"activations.bf16")),
                 dict(shape=[k,n], dtype="i8", file=str(inputs/"q_weights.i8"))]
    output = dict(shape=[m,n], dtype="bf16")
    kernel = (inputs/"q.kernel.mlir").read_text()
    if args.row_first:
        kernel = kernel.replace('unit = "MXM"', 'projection_loop_order = "token_rows_first", unit = "MXM"')
    node = dict(name="self_attn_q_gemm", kernel=kernel,
                inputs=[dict(constant=i, shape=c["shape"], dtype=c["dtype"])
                        for i,c in enumerate(constants)], outputs=[output])
    indices = list(range(m*n))
    graph = dict(format="ftlpu.logical-kernel-graph.v1", constants=constants, nodes=[node],
                 outputs=[dict(**output, segments=[dict(node=0, output=0, indices=indices, positions=indices)])])
    (out/"graph.json").write_text(json.dumps(graph,separators=(",",":")))
    del graph, indices
    env = {key:value for key,value in os.environ.items() if not key.startswith("FTLPU_")}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo")

    def run(area, name, *arguments):
        exe = args.build.resolve()/area/(name + (".exe" if os.name=="nt" else ""))
        with (out/(name+".log")).open("wb") as log:
            subprocess.run([exe, *arguments], cwd=out, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)

    summary = dict(shape_mkn=[m,k,n], weight=meta["source"], scale=meta["scale"],
                   precision=meta["profile"], checkpoint_sha256=meta["checkpoint_sha256"],
                   limit_relative_l2=0.001, elementwise_rtol=0.008, elementwise_atol=0.00002)
    (out/"summary.json").write_text(json.dumps(dict(summary,status="running"),indent=2))
    try:
        run("compiler","ftlpu-graph-compile","--input","graph.json","--output","schedule.mlir",
            "--target-config",args.target.resolve(),"--inputs-dir",out)
        run("compiler","ftlpu_opt","--input","schedule.mlir","--output","command.mlir",
            "--target-config",args.target.resolve(),"--pipeline","ftlpu-schedule-to-commands",
            "--icu-compression","raw-macro","--sxm-architecture","fifo")
        run("compiler","ftlpu-translate","--input","command.mlir","--output","test.ftlpu",
            "--icu-compression","raw-macro","--verify-icu-issues")
        run("runtime","compiled_stage_file_runner","test.ftlpu","inputs.txt","actual","runtime.pipeline.csv")
        run("runtime","ftlpu_icu_program_export","actual.runtime.ftlpu","runtime_icu_programs",
            "--pre-execution-dir","actual.pre_execution","--compute-imem-segments")
        summary["runtime"] = runtime_metrics(out)
        plan = json.loads((out/"graph_plan.json").read_text())
        for strategy in plan["strategy_selections"]:
            if strategy["selected"] not in ("weight_page_first", "token_rows_first"):
                continue
            summary["tiling"] = strategy
            if args.row_first and strategy["selected"] != "token_rows_first":
                raise ValueError("compiler did not honor the token-row-first comparison")
            if strategy["selected"] == "weight_page_first":
                pages = plan["weight_page_placements"]
                if (len(pages) != strategy["column_pages"]
                        or summary["runtime"]["weight_page_prefetches"] != len(pages)
                        or any(p["last_consumer_node"]-p["consumer_node"]+1 != strategy["row_tiles"]
                               for p in pages)):
                    raise ValueError("weight page was not retained through every row tile")
        sys.path.insert(0,str(root/"tools"))
        from run_dense_pipelines import embedded_viewer
        embedded_viewer(root/"tools/pipeline_viewer",out/"runtime.pipeline.csv",out/"pipeline.html",f"Wan Q GEMM {m}×{k}×{n}")
        def bf16(name):
            return (np.fromfile(name,"<u2").astype("u4")<<16).view("f4").reshape(m,n)
        actual = bf16(out/"actual.0.bin")
        expected = bf16(inputs/"q_before_bias.expected.bf16")
        fp32 = np.fromfile(inputs/"q_before_bias.fp32","<f4").reshape(m,n)
        def relative(reference):
            return float(np.linalg.norm(actual-reference)/np.linalg.norm(reference))
        summary.update(relative_l2_w8=relative(expected),relative_l2_fp32=relative(fp32),
                       bit_matches=int(np.count_nonzero(actual==expected)), elements=m*n,
                       max_abs_w8=float(np.max(np.abs(actual-expected))))
        if (not np.isfinite(actual).all() or summary["relative_l2_w8"]>summary["limit_relative_l2"]
                or summary["runtime"]["host_operations"] != 0):
            raise ValueError("W8A16 projection acceptance or hardware execution failed")
        np.testing.assert_allclose(actual,expected,rtol=summary["elementwise_rtol"],atol=summary["elementwise_atol"])
        summary["status"]="passed"
    except Exception as exc:
        summary.update(status="failed",error=str(exc))
        raise
    finally:
        (out/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
