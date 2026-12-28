"""Sum measured, serial H3 FFN requests from a compiler row program.

Each requestN directory must have its own trace and linked ICU export.
Host gaps between separate runs cannot be measured from these local clocks.
Use row_program_audit.py separately for input and numerical checks.
"""

import argparse
import json
from pathlib import Path

from h3_ffn_sequence_windows import HIDDEN, TILE, check
from row_program_timing import audit


def windows(program, outputs):
    check(program["format"] == "ftlpu.row_program.v1" and program["dtype"] == "bf16"
          and program["width"] == HIDDEN and program["matrix_word"] == TILE,
          "expected a MAX H3 BF16 row program")
    items = program["requests"]
    check(isinstance(items, list) and items, "empty row program")
    covered = padding = 0
    for i, item in enumerate(items):
        tail = i == len(items) - 1
        live, rows = item["live_rows"], item["physical_rows"]
        check(type(live) is int and type(rows) is int and 0 < live <= rows
              and item["index"] == i and item["row"] == covered
              and rows == program["tail_rows" if tail else "main_rows"]
              and (tail or live == rows) and item["byte_offset"] == covered * HIDDEN * 2
              and item["byte_count"] == live * HIDDEN * 2,
              f"invalid row interval for request{i}")
        covered += live
        padding += rows - live
    check(covered == program["rows"] and padding == program["padding"],
          "incomplete row coverage or incorrect padding")

    measured = []
    for i, item in enumerate(items):
        request = outputs / f"request{i}"
        try:
            result = audit(request, item["physical_rows"], item["live_rows"])
        except (OSError, ValueError, KeyError, IndexError) as error:
            raise ValueError(f"{request} failed timing validation ({error})") from error
        measured.append(dict(index=i, row=item["row"], **result))

    def total(key):
        return sum(r[key] for r in measured)

    # Charge intermediate readbacks, including the gap between readiness and
    # download, exactly once. The last readback is outside both windows.
    internal = sum(r["post_ready_to_download_end"] for r in measured[:-1])
    full = sum(r["input_to_ready"]["cycles"] for r in measured) + internal
    net = sum(r["net"]["cycles"] for r in measured)
    check(full == total("ingress") + total("pure_wait") + net + internal,
          "inconsistent serial window accounting")
    mx, vx, mac = total("mxm_slots"), total("vxm_slots"), total("logical_mac")

    def window(cycles):
        return dict(cycles=cycles, mxm_pct=100*mx/(4*cycles), vxm_pct=100*vx/(16*cycles),
                    logical_mac_pct=100*mac/(4*TILE*TILE*cycles))

    last = measured[-1]
    return dict(mode="serial_accounting_from_all_request_traces", rows=covered,
                requests=len(items), padded_rows=padding, units=dict(mxm=4, vxm=16),
                mxm_slots=mx, vxm_slots=vx, logical_mac=mac, both=total("both"),
                dual_idle=total("dual_idle"), ingress=total("ingress"), pure_wait=total("pure_wait"),
                intermediate_post_ready=internal,
                intermediate_downloads=total("diagnostic")-last["diagnostic"],
                final_diagnostic=last["diagnostic"],
                through_final_download=full+last["post_ready_to_download_end"],
                input_to_ready=window(full), net=window(net), per_request=measured)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True,
                        help="Directory containing requestN trace and ICU directories")
    args = parser.parse_args()
    try:
        print(json.dumps(windows(json.loads(args.manifest.read_bytes()), args.outputs), indent=2))
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        parser.error(str(error))
