"""Project or audit a sequence of independent H3 layer-0 S320 FFN requests.

--baseline is the nvx2-bw-hold-20261225 evidence directory. Without --trace-dir
the S320 trace is a cost model only. With --trace-dir ROOT, every tile requires
ROOT/request{index}/runtime.pipeline.csv (zero-based). No incomplete run is
extrapolated. This checks timing, not the numerical output or input provenance.
"""
import argparse
import copy
import json
from pathlib import Path

from h3_ffn_mixed_evidence import check, ev, read_columns, records


TILE = 320
HIDDEN = 5376
INTERMEDIATE = 14336


def read_request(path, icu):
    raw = path.read_bytes()
    spans = {name: [] for name in ("Session.Invocation", "C2C.HostInput", "C2C.HostOutput")}
    for row in ev.csv_rows(raw):
        if row["resource"] in spans:
            spans[row["resource"]].extend(ev.ranges(row))
    (begin, end), = spans["Session.Invocation"]
    (output_start, output_end), = spans["C2C.HostOutput"]
    check(spans["C2C.HostInput"] and all(b <= begin for a, b in spans["C2C.HostInput"]),
          f"{path}: expected cold host ingress")
    check(output_start >= end, f"{path}: early output")
    commands, frames, runs = icu
    # Decode compressed intervals, exclude only arithmetic-idle PageReadyWait
    # and cross-check MXM trains and non-bypass VXM issues against the ICU.
    first, diagnostic, net, matrix, vector = ev.pipeline(
        raw, copy.deepcopy(frames), commands, runs, {}, begin, end)
    check(diagnostic == output_end - output_start, f"{path}: download span")
    return dict(trace_sha256=ev.sha(raw), input_start=first, invocation=[begin, end],
                ingress=begin-first, pure_wait=end-begin-int(net.sum()),
                net=int(net.sum()), input_to_ready=end-first,
                post_ready_to_download_end=output_end-end, diagnostic=diagnostic,
                mxm_slots=int(matrix.sum()), vxm_slots=int(vector.sum()),
                both=int(((matrix > 0) & (vector > 0)).sum()),
                dual_idle=int(((matrix == 0) & (vector == 0) & net).sum()))


def load_baseline(directory):
    result = json.loads((directory / "balanced.runtime.json").read_bytes())
    dev = directory / "balanced"
    ids = json.loads((dev / "evidence.json").read_bytes())
    check(result["mismatches"] == 0 and result["compared"] == TILE * HIDDEN
          and ids["output"] == result["output"], "unverified S320 control")
    commands, frames = read_columns(dev / "icu")
    runs = [r for r in records(dev / "icu/native_mxm_runs.csv") if r["stream"] == "compute"]
    icu = commands, frames, runs
    baseline = read_request(dev / "runtime.pipeline.csv", icu)
    check(ids["pipeline"] == result["pipeline"] == baseline["trace_sha256"], "baseline trace")
    for name in ("ingress", "pure_wait", "diagnostic", "mxm_slots", "vxm_slots",
                 "invocation", "both", "dual_idle", "input_start"):
        check(baseline[name] == result[name], f"baseline mismatch in {name}")
    for name in ("input_to_ready", "net"):
        check(baseline[name] == result[name]["cycles"], f"baseline mismatch in {name}")
    return baseline, icu, sum(p["weight_bytes"] for p in result["page_rows"])


def summarize(rows, requests, baseline, weight_bytes):
    count = len(requests)
    check((count-1)*TILE < rows <= count*TILE, "row count and request count differ")

    def total(key):
        return sum(r[key] for r in requests)

    mx, vx = total("mxm_slots"), total("vxm_slots")
    mac = 3 * rows * HIDDEN * INTERMEDIATE
    check(mx == count * baseline["mxm_slots"] and vx == count * baseline["vxm_slots"],
          "executed work differs from the S320 program")
    internal = total("post_ready_to_download_end") - requests[-1]["post_ready_to_download_end"]
    full = total("input_to_ready") + internal
    net = total("net")
    check(full == total("ingress") + total("pure_wait") + net + internal, "window accounting")

    def window(cycles, reference):
        # The physical tile always issues a full-width program. Logical MACs
        # must exclude all padded rows, even when the padded outputs are zero.
        target = count * reference
        logical_target = rows * reference // TILE
        return dict(cycles=cycles, mxm_pct=100*mx/(4*cycles), vxm_pct=100*vx/(16*cycles),
                    logical_mac_pct=100*mac/(4*TILE*TILE*cycles),
                    matches_s320_physical=cycles <= target,
                    matches_s320_logical=cycles <= logical_target,
                    min_cycles_to_save_for_physical=max(0, cycles-target),
                    min_cycles_to_save_for_logical=max(0, cycles-logical_target))

    # Bounds only. Neither overlap of intermediate stores nor retaining weights
    # for free is implemented by the independent package runner.
    detached = full-internal
    no_wait = detached-total("pure_wait")
    return dict(rows=rows, requests=count, tail_live_rows=rows-(count-1)*TILE,
                padded_rows=count*TILE-rows, useful_row_pct=100*rows/(count*TILE),
                physical_weight_bytes_if_reloaded=count*weight_bytes,
                mxm_slots=mx, vxm_slots=vx, logical_mac=mac,
                ingress=total("ingress"), pure_wait=total("pure_wait"),
                both=total("both"), dual_idle=total("dual_idle"),
                intermediate_post_ready=internal,
                intermediate_downloads=total("diagnostic")-requests[-1]["diagnostic"],
                final_diagnostic=requests[-1]["diagnostic"],
                through_final_download=full+requests[-1]["post_ready_to_download_end"],
                input_to_ready=window(full, baseline["input_to_ready"]),
                net=window(net, baseline["net"]),
                hypothetical_only=dict(
                    no_intermediate_readback=window(detached, baseline["input_to_ready"]),
                    no_intermediate_readback_or_page_wait=window(no_wait, baseline["input_to_ready"]),
                    wait_cycles_to_hide_for_same_mxm_if_downloads_remain=max(
                        0, full-count*baseline["input_to_ready"]),
                    page_wait_available=total("pure_wait")))


def evaluate(rows, directory, trace_dir=None):
    check(rows > 0, "expected a positive FFN row count")
    base, icu, weight_bytes = load_baseline(directory)
    count = (rows + TILE - 1) // TILE
    measured = trace_dir is not None
    requests = []
    for index in range(count):
        if measured:
            path = trace_dir / f"request{index}" / "runtime.pipeline.csv"
            request = read_request(path, icu)
        else:
            request = base
        requests.append(request)
    report = dict(
        mode="serial_accounting_from_all_request_traces" if measured else "prediction_from_s320",
        scope="H3 layer 0 W8 FFN, BF16 in/out, no persistent state",
        scope_limits="Timing only. No full-sequence numerical validation by this script.",
        timing="Independent cold starts serialized without host gaps. Each intermediate "
               "download is charged. Only the last diagnostic download is outside the total.",
        net_definition="Union of serialized Session.Invocation spans minus PageReadyWait "
                       "ticks without MXM or VXM arithmetic.",
        mxm_units=4, vxm_units=16, tile_rows=TILE, input_output_shape=[rows, HIDDEN],
        baseline_trace_sha256=base["trace_sha256"],
        baseline=summarize(TILE, [base], base, weight_bytes),
        sequence=summarize(rows, requests, base, weight_bytes))
    if measured:
        report["requests"] = [dict(index=i, live_rows=min(TILE, rows-i*TILE), **r)
                              for i, r in enumerate(requests)]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.rows, args.baseline, args.trace_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["mode"], report["sequence"]["input_to_ready"], report["sequence"]["net"])


if __name__ == "__main__":
    main()
