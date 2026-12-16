"""Run or recheck one complete visual QK head in independent CModel calls."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from minimax_h3_text_qk_native_test import (
    ROOT, REVISION, compare, file_hash, measure_model_compute, native_dot_reference,
    save_summary, visual_qk)
from run_dense_pipelines import embedded_viewer


def collect(args, report):
    topo = json.loads(args.target.read_text(encoding="utf-8-sig"))["topology"]
    args.query_start = 0
    args.tokens = 1797
    q, k = visual_qk(args, report)
    rows, depth = q.shape
    scores = np.empty((rows, len(k)), dtype="<f4")
    offset = 0
    trace, index = [], []
    for start in range(0, rows, args.rows):
        end = min(rows, start + args.rows)
        part = args.out / f"q{start:04d}"
        if not args.verify_existing:
            subprocess.run([
                sys.executable, "-B", Path(__file__).with_name("minimax_h3_text_qk_native_test.py"),
                "--visual", "--query-start", str(start), "--tokens", str(end-start),
                "--source", args.source, "--target", args.target, "--out", part,
                "--head", str(args.head), "--build", args.build], check=True)
        rec = json.loads((part / "summary.json").read_bytes())
        expected = dict(status="passed", query_start=start, shape=[end-start, len(k)],
                        head=args.head, revision=REVISION, target_sha256=report["target_sha256"],
                        checkpoint_sha256=report["checkpoint_sha256"], qk_sha256=report["qk_sha256"],
                        output_sha256=file_hash(part / "actual.0.bin"),
                        executable_sha256=file_hash(part / "test.ftlpu"))
        if any(rec[field] != value for field, value in expected.items()):
            raise ValueError(f"mismatched result in {part}")
        for name, data in [("q", q[start:end]), ("k", k)]:
            if (part / (name + ".bf16")).read_bytes() != (data.view("<u4") >> 16).astype("<u2").tobytes():
                raise ValueError(f"wrong {name} input at {part}")
        scores[start:end] = np.fromfile(part / "actual.0.bin", "<f4").reshape(end-start, len(k))
        rt = rec["runtime"]
        with (part / "runtime.pipeline.csv").open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not start:
                fields = reader.fieldnames
            if fields != reader.fieldnames:
                raise ValueError("inconsistent runtime CSV schema")
            events = list(reader)
        if (not any(row["resource"] == "C2C.HostInput" and int(row["start"]) == 0 for row in events)
                or not any(row["resource"] == "C2C.HostOutput"
                           and int(row["start"]) == rt["output_ready_cycle"]
                           and int(row["end"]) == rt["total_cycles_including_readback"] for row in events)):
            raise ValueError(f"missing runtime boundary at {part}")
        for row in events:
            for field in ("start", "end"):
                row[field] = offset + int(row[field])
            row["detail"] += f" query_rows=[{start},{end})"
        trace.extend(events)
        programs = part / "runtime_icu_programs"
        for path in (programs / "index.csv", programs / "native_mxm_runs.csv", part / "actual.runtime.ftlpu"):
            if not path.stat().st_size:
                raise ValueError(f"missing program in {part}")
        index.append((start, end, offset, part.name + "/runtime_icu_programs/index.csv",
                      part.name + "/runtime_icu_programs/native_mxm_runs.csv",
                      part.name + "/actual.runtime.ftlpu"))
        report["segments"].append(dict(start=start, end=end, offset=offset, directory=part.name,
                                       sha256=rec["output_sha256"], runtime=rt))
        offset += rt["total_cycles_including_readback"]
        save_summary(args.out, report)

    # Include intermediate readbacks. Only the last diagnostic readback is excluded.
    final_read = rt["diagnostic_readback_cycles"]
    ready = offset - final_read
    csv_path = args.out / "runtime.pipeline.csv"
    with csv_path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(trace)
    with (args.out / "icu_index.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["first_query", "end_exclusive", "cycle_offset", "icu", "mxm", "image"])
        writer.writerows(index)
    embedded_viewer(ROOT / "tools/pipeline_viewer", csv_path, args.out / "pipeline.html",
                    f"H3 Visual VAE S{rows} QK head {args.head} · {len(index)} independent calls")

    first = json.loads((args.out / "q0000/summary.json").read_bytes())["compute_utilization"]
    usage = measure_model_compute(args.out, ready, first["mxms_per_hemisphere"],
                                  first["macs_per_mxm_cycle"], {"qk": scores.size * depth},
                                  vxm_slots=first["vxm_control_slots"])
    def total(field):
        return sum(seg["runtime"][field] for seg in report["segments"])
    net = usage["compute_window"]
    if net["invocation_cycles"] != total("invocation_cycles") or usage["period_cycles"] != ready:
        raise ValueError("incorrect trace alignment")
    runtime = dict(input_cycles=total("input_cycles"), invocation_cycles=total("invocation_cycles"),
                   weight_page_runtime_wait_cycles=total("weight_page_runtime_wait_cycles"),
                   intermediate_readback_cycles=total("diagnostic_readback_cycles") - final_read,
                   diagnostic_readback_cycles=final_read, output_ready_cycle=ready,
                   total_cycles_including_readback=offset, host_operations=total("host_operations"),
                   lpu_clock_hz=rt["lpu_clock_hz"], ddr_peak_bytes_per_second=rt["ddr_peak_bytes_per_second"])
    if runtime["host_operations"]:
        raise ValueError("unexpected host operator")
    report.update(runtime=runtime, compute_utilization=usage, shape=list(scores.shape),
                  phase="full matrix verification", logical_macs=scores.size * depth)
    save_summary(args.out, report)
    ref = native_dot_reference(q, k, topo["lanes_per_tile"])
    def metrics(data):
        return compare(scores.ravel(), data.ravel(), report["rtol"], report["atol"])
    report.update(hardware_order=metrics(ref), fp32_same_input=metrics(q @ k.T),
                  bit_differences=int(np.count_nonzero(scores.view("<u4") != ref.view("<u4"))))
    check = report["hardware_order"]
    if (not np.isfinite(scores).all() or check["outside_tolerance"]
            or check["relative_l2"] > report["limit_relative_l2"]):
        raise ValueError("mismatch in assembled QK")
    scores.tofile(args.out / "assembled.f32")
    report.update(status="passed", phase="verified", output_sha256=file_hash(args.out / "assembled.f32"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "source", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--build", type=Path, default=ROOT / "build-max")
    cli.add_argument("--rows", type=int, default=320)
    cli.add_argument("--head", type=int, default=0)
    cli.add_argument("--verify-existing", action="store_true")
    args = cli.parse_args()
    if (not 0 <= args.head < 32 or not 1 <= args.rows <= 320
            or args.out.resolve() == args.source.resolve()):
        cli.error("expected head 0..31, 1..320 queries per call and separate output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(status="running", phase="segments", revision=REVISION, head=args.head,
                  source=str(args.source.resolve()), target_sha256=file_hash(args.target),
                  command=sys.argv, rtol=.008, atol=2e-5, limit_relative_l2=.001,
                  segments=[], persistent_state=[], timeline="concatenated independent CModel calls")
    try:
        collect(args, report)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        save_summary(args.out, report)
