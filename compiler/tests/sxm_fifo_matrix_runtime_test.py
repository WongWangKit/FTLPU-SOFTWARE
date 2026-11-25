"""Validate the MAX FIFO hardware fixture with the production raw-macro toolchain."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build, target, out = (path.resolve() for path in (args.build, args.target, args.out))
    out.mkdir(parents=True, exist_ok=True)
    profile = json.loads(target.read_text(encoding="utf-8"))
    if profile["target"]["name"] != "ftlpu-max":
        raise ValueError("the timing fixture targets ftlpu-max")
    width = 320
    fixture = Path(__file__).with_name("Inputs") / "sxm_fifo_max.schedule.mlir"

    def element(row, col):
        return (row * 173 + col * 43 + (row ^ col) * 7) & 65535

    inputs, expected = [], []
    for plane in range(2):
        src = out / f"in{plane}.bin"
        src.write_bytes(bytes((element(row, col) >> (8 * plane)) & 255
                              for row in range(width) for col in range(width)))
        inputs.append(str(src))
        expected.append(bytes((element(col, row) >> (8 * plane)) & 255
                              for row in range(width) for col in range(width)))
    (out / "inputs.txt").write_text("\n".join(inputs) + "\n")

    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo")

    def run(area, tool, *arguments):
        exe = build / area / (tool + (".exe" if os.name == "nt" else ""))
        with (out / (tool + ".log")).open("wb") as log:
            subprocess.run([exe, *arguments], cwd=out, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    result = dict(profile=profile["target"]["name"], shape=[width, width],
                  scope="planar MEM -> SXM FIFO -> planar MEM", input_planes=2)
    try:
        run("compiler", "ftlpu_opt", "--input", fixture, "--output", "command.mlir",
            "--pipeline", "ftlpu-schedule-to-commands", "--target-config", target,
            "--icu-compression", "raw-macro", "--sxm-architecture", "fifo")
        run("compiler", "ftlpu-translate", "--input", "command.mlir", "--output", "test.ftlpu",
            "--icu-compression", "raw-macro", "--verify-icu-issues")
        run("runtime", "compiled_stage_file_runner", "test.ftlpu", "inputs.txt", "actual", "runtime.pipeline.csv")
        for plane in range(2):
            if (out / f"actual.{plane}.bin").read_bytes() != expected[plane]:
                raise RuntimeError(f"FIFO transpose byte-plane {plane} mismatch")
        run("runtime", "ftlpu_icu_program_export", "actual.runtime.ftlpu", "runtime_icu_programs",
            "--pre-execution-dir", "actual.pre_execution", "--compute-imem-segments")
        with (out / "runtime.pipeline.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        def events_for(resource):
            return [row for row in rows if row["resource"] == resource]
        input_events = events_for("C2C.HostInput")
        invocation = events_for("Session.Invocation")
        readback = events_for("C2C.HostOutput")
        if len(input_events) != 2 or len(invocation) != 1 or len(readback) != 1:
            raise RuntimeError("missing runtime C2C input, compute, or readback interval")
        fifo = [row for row in rows if "architecture=fifo" in row.get("detail", "")]
        if len(fifo) != 1:
            raise RuntimeError(f"expected one FIFO transpose event, found {len(fifo)}")
        detail = fifo[0]["detail"].split()
        if not {"exchange=odd_even_adjacent", "exchange_stages=20",
                "output_offset=359", "initiation_interval=320"}.issubset(detail):
            raise RuntimeError(f"unexpected runtime FIFO geometry: {detail}")
        with (out / "runtime_icu_programs/index.csv").open(newline="") as stream:
            sxm = [row for row in csv.DictReader(stream)
                   if row["resource"] == "sxm_transpose" and row["active"] == "1"]
        if len(sxm) != 1 or int(sxm[0]["coarse_instructions"]) != 1:
            raise RuntimeError("expected one executed SXM ICU instruction")
        result.update(status="passed", matched_bytes=2 * width**2, trace_records=len(rows),
                      fifo_event=fifo[0], sxm_imem_words=int(sxm[0]["imem_words"]),
                      host_input_cycles=sum(int(row["end"]) - int(row["start"]) for row in input_events),
                      invocation_cycles=int(invocation[0]["end"]) - int(invocation[0]["start"]),
                      readback_cycles=int(readback[0]["end"]) - int(readback[0]["start"]),
                      trace_end_exclusive=max(int(row["end"]) for row in rows))
    except Exception as error:
        result.update(status="failed", error=str(error))
        raise
    finally:
        (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
