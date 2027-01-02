"""Verify independent width and row-split cases with the same actual NVX2 issue checks as S320."""
from pathlib import Path
import sys
import re
import json

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "compiler/tests"))
from h3_block_evidence import window, utilization, records, load, sha, require


def audit(root):
    local, host = root / 'small29', root / 'aff29'
    runner = (host / "binaries.sha256").read_text().splitlines()[0].split()[0]
    ledger = dict(server="gpu01", runner=runner, archive=sha(root / "aff29-gpu01.tgz"),
                  source=sha(local.with_suffix(".tgz")), cases={})
    times = (host / "verify.log").read_text()
    durations = re.findall(r"^real\s+(\d+)m([\d.]+)s", times, re.M)
    require(len(durations) == 3 and (host / "finish.utc").is_file(), "unfinished run")
    for name, dur in zip(("norm", "narrow", "quarter"), durations):
        case = local / name
        actual = host / name / "actual"
        review = load(case / "review.json")
        require(sha(actual / "output0.bin") == sha(case / "golden.bin") == review["native_reference"],
                "BF16 output mismatch")
        require(sha(case / "device/task0.ftlpu") == review["image"], "image mismatch")
        require("host_operations=0" in (actual.parent / "run.log").read_text(), "host calculation")
        t, signals = window(actual)
        require(t["mxm_slots"] == t["pure_wait"] == 0, "unexpected matrix or weight work")
        icu = actual / "task0/icu"
        frames = list(records(icu / "vxm_program.csv"))
        require(len(frames) == review["frames"] and [int(r["accept_cycle"]) for r in frames]
                == np.flatnonzero(signals["VXM.Command"]).tolist(), "unexpected frame timing")
        require(all(r["isa"] == "NVX2" for r in frames), "unexpected VXM ISA")
        info = dict(width=review["width"], frames=len(frames), output=review["native_reference"],
                    compiler=review["compiler"], linked=sha(actual / "task0/actual.runtime.ftlpu"),
                    image=review["image"], package=sha(case / "device/model.ftlpum"),
                    program=sha(icu / "vxm_program.csv"), trace=sha(actual / "runtime.pipeline.csv"),
                    seconds=int(dur[0])*60+float(dur[1]), bit_errors=0, timing=t,
                    total=utilization(t["ready"], 0, t["vxm_slots"], 0),
                    net=utilization(t["net"], 0, t["vxm_slots"], 0))
        print(name, info["width"], info["frames"], t["ready"], t["net"], t["store"], flush=True)
        ledger["cases"][name] = info
    return ledger


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("micro.py <archive root> <result.json>")
    data = audit(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
