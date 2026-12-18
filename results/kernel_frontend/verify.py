"""Check archived hashes and recompute utilization from the local execution traces."""
import hashlib
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from lpu32_trace_utilization import measure_trace


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(folder, record):
    for filename, expected in record["hashes"].items():
        assert digest(folder / filename) == expected, folder / filename
    perf = record.get("perf", record)
    if "summary" in record:
        assert digest(folder / "runtime.pipeline.csv") == perf["trace_sha256"]
        assert record["summary"]["host_operations"] == 0
        m, _, n = record["summary"]["shape"]
        assert record["summary"]["exact_fp32"] == m * n
    else:
        assert "host_operations=0" in (folder / "compiled_stage_file_runner.log").read_text().split()
        if (folder / "expected.bin").exists():
            assert digest(folder / "expected.bin") == digest(folder / "actual.0.bin")
        else:
            summary = json.loads((folder / "summary.json").read_bytes())
            assert summary["status"] == "passed" and summary["mismatches"] == 0
    trace = measure_trace(folder, None, mxms_per_hemisphere=2, vxm_slots=16)
    for key, field in (("total", "input_to_output_ready"), ("net", "compute_window")):
        for metric in ("cycles", "mxm", "vxm"):
            assert perf[key][metric] == trace[field][metric], (folder, key, metric)
        macs = perf.get("meta", perf)["logical_macs"]
        assert perf[key]["mac"] == macs / (4 * 320 * 320 * perf[key]["cycles"])
    programs = {p.name: digest(p) for p in (folder / "runtime_icu_programs").glob("*.bin")}
    assert programs, folder
    print(folder.name, len(programs), "ICU binaries")
    return programs


def main():
    probes = json.loads((BASE / "comparison.json").read_bytes())
    for name, current in probes["current"].items():
        prior = probes["previous"][name]
        for key in ("hashes", "perf", "summary"):
            assert current[key] == prior[key], (name, key)
        assert check(ROOT / current["path"], current) == check(ROOT / prior["path"], prior)
    graphs = json.loads((BASE / "graph_performance.json").read_bytes())
    programs = {}
    for name, records in graphs.items():
        previous, current = records["previous"], records["current"]
        assert current["hashes"]["actual.0.bin"] == previous["hashes"]["actual.0.bin"]
        programs[name] = check(BASE / name, current)
    assert programs["video"] == programs["aten/fx_sdpa"]
    for case in json.loads((BASE / "fixtures.json").read_bytes()).values():
        assert case["current"] == case["previous"]
    print("Verified frontend evidence")


if __name__ == "__main__":
    main()
