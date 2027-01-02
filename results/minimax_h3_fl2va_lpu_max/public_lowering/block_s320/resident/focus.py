"""Locate audited logical transitions on the unmodified whole-block trace."""

from pathlib import Path
import json
import sys

import numpy as np

root = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(root / "compiler" / name) for name in ("tests", "tools")]
from h3_block_evidence import MXM, VXM, emit_intervals, records, vxm_bypass
from h3_block_link import require, sha


def load(path):
    return json.loads(path.read_bytes())


def select_views(folder):
    trace = folder / "runtime.pipeline.csv"
    summary, detail = (load(folder / f"{f}.json") for f in ("summary", "transition"))
    views = load(folder / "ranges.json")
    require(summary["pipeline_sha256"] == sha(trace), "different whole-block pipeline")
    end = summary["total"]["cycles"]
    wait, sxm = "ICU.PageReadyWait", ["SXM.E.Transpose", "SXM.W.Transpose"]
    masks = {key: np.zeros(end, dtype=bool) for key in MXM + VXM + sxm + [wait]}
    for row in records(trace):
        name = row["resource"]
        if name not in masks or (name in VXM and vxm_bypass(row["detail"])):
            continue
        for a, b in emit_intervals(row):
            require(0 <= a < b <= end, "compute or wait outside measurement")
            masks[name][a:b] = True
    mxm = np.sum([masks[k] for k in MXM], axis=0)
    vxm = np.sum([masks[k] for k in VXM], axis=0)
    fifo = masks[sxm[0]] | masks[sxm[1]]
    idle = (mxm == 0) & (vxm == 0)
    pure = masks[wait] & idle
    for key, value in (("mxm_slots", mxm.sum()), ("vxm_slots", vxm.sum()), ("pure_wait", pure.sum())):
        require(value == summary[key], key)
    reported = {}
    for stage, label in (("attention", "QKV → O"), ("ffn", "W1 ↔ W2")):
        seg = summary["packages"][stage]
        require(detail[stage]["pipeline_sha256"] == seg["trace"], "stage trace mismatch")
        begin, stop = seg["begin"] + seg["timing"]["input"], seg["output_ready"]
        active = np.flatnonzero(~pure[begin:stop]) + begin
        require(len(active) == seg["net"]["cycles"] == detail[stage]["whole"]["cycles"], stage)
        window = detail[stage]["transition"]
        a, b = window["begin"], window["end"]
        require(0 < a < b < len(active), "missing inner boundary")
        # The interval starts at the end of the preceding active cycle and
        # ends before the first cycle of the next phase. Preserve all stalls.
        lo, hi = int(active[a - 1]) + 1, int(active[b])
        span = slice(lo, hi)
        ticks = hi - lo
        waits = int(pure[span].sum())
        checks = dict(cycles=ticks-waits, mxm_slots=int(mxm[span].sum()),
                      vxm_slots=int(vxm[span].sum()), both=int(((mxm[span] > 0) & (vxm[span] > 0)).sum()),
                      neither=int(idle[span].sum()) - waits,
                      neither_but_sxm=int((idle[span] & ~pure[span] & fifo[span]).sum()))
        for key, value in checks.items():
            require(window[key] == value, (stage, key, value))
        require([lo, hi] not in views.values(), "ambiguous zoom")
        views[label] = [lo, hi]
        reported[stage] = dict(label=label, start=lo, end=hi, cycles=ticks,
                               net=checks["cycles"], pure_wait=waits, idle_net=checks["neither"],
                               simultaneous=checks["both"], mxm_slots=checks["mxm_slots"],
                               vxm_slots=checks["vxm_slots"], idle_with_sxm=checks["neither_but_sxm"],
                               mxm_total=checks["mxm_slots"]/(4*ticks), mxm_net=window["mxm_util"],
                               vxm_total=checks["vxm_slots"]/(16*ticks),
                               vxm_net=checks["vxm_slots"]/(16*checks["cycles"]))
    require(len(views) == len({tuple(pair) for pair in views.values()}), "duplicate ranges")
    return views, dict(pipeline_sha256=summary["pipeline_sha256"], windows=reported)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    view, report = select_views(path)
    for name, value in (("viewer-ranges", view), ("focus", report)):
        (path / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    for name, row in report["windows"].items():
        print(name, row["start"], row["end"], row["net"], row["pure_wait"])
