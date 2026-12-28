"""Audit one executed H3 W8 FFN row tile on MAX using its linked ICU and pipeline.

The timing audit is independent of the numerical check in row_program_audit.py.
Use --live-rows for a partial final request so padding does not count as useful MACs.
"""

import argparse
import json
from pathlib import Path

from h3_ffn_mixed_evidence import check, read_columns, records
from h3_ffn_sequence_windows import HIDDEN, INTERMEDIATE, TILE, read_request


def audit(device, rows, live_rows=None):
    live = rows if live_rows is None else live_rows
    check(TILE <= rows <= 2*TILE and rows % 8 == 0 and 0 < live <= rows,
          "expected an aligned physical row count and a nonempty live prefix")
    trace = device / "runtime.pipeline.csv"
    if not trace.is_file():
        trace = device / "task0" / "runtime.pipeline.csv"
    icu = next((base / name for base in (device, device / "task0")
                for name in ("icu", "runtime_icu_programs")
                if (base / name / "native_mxm_runs.csv").is_file()), None)
    check(trace.is_file() and icu is not None, f"missing runtime trace or ICU in {device}")
    commands, frames = read_columns(icu, rows)
    runs = [r for r in records(icu / "native_mxm_runs.csv") if r["stream"] == "compute"]
    # W1 computes two independent halves. W2 has the transposed tile counts.
    # K and N tiles remain 320 wide even when M is larger.
    blocks = (INTERMEDIATE + TILE - 1) // TILE
    hidden_words = (HIDDEN + TILE - 1) // TILE
    tiles = 3 * blocks * hidden_words
    check(len(runs) == tiles and
          all(int(r["count"]) == rows and int(r["interval"]) == 1 for r in runs),
          "unexpected MXM Compute extent or issue interval")
    result = read_request(trace, (commands, frames, runs))
    mx, vx = result["mxm_slots"], result["vxm_slots"]
    # Seven non-bypass SwiGLU columns per block and three FP32 adds per W2 word.
    check(mx == rows * tiles and vx == rows * (7*blocks + 3*hidden_words),
          "executed work differs from the H3 FFN program")
    check(result["ingress"] > 0 and result["diagnostic"] > 0 and result["net"] > 0 and
          result["input_to_ready"] == result["ingress"] + result["pure_wait"] + result["net"],
          "invalid cold invocation accounting")
    mac = 3 * live * HIDDEN * INTERMEDIATE

    def window(cycles):
        return dict(cycles=cycles, mxm_pct=100*mx/(4*cycles), vxm_pct=100*vx/(16*cycles),
                    logical_mac_pct=100*mac/(4*TILE*TILE*cycles))

    result.update(rows=rows, live_rows=live, logical_mac=mac, units=dict(mxm=4, vxm=16),
                  mxm_runs=len(runs), frames=len(frames), gates=blocks, w2_frames=len(frames)-blocks,
                  input_to_ready=window(result["input_to_ready"]), net=window(result["net"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, type=Path)
    parser.add_argument("--rows", required=True, type=int, help="Physical M in the executed image")
    parser.add_argument("--live-rows", type=int, help="Logical rows when a tail is padded")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.device, args.rows, args.live_rows), indent=2))
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.error(str(error))
