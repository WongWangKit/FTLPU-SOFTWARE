"""Publish representative full and tail requests using the offline Pipeline Viewer."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


def publish(device, viewer, directory, index, timing, proof):
    source = device / "actual" / f"request{index}"
    result = timing["per_request"][index]
    rows = result["rows"]
    check = proof["requests"][index]
    raw = (source / "runtime.pipeline.csv").read_bytes()
    if (hashlib.sha256(raw).hexdigest() != result["trace_sha256"]
            or check["pipeline"] != result["trace_sha256"]
            or check["sha256"] != hashlib.sha256((source / "output0.bin").read_bytes()).hexdigest()):
        raise ValueError("sample content changed")
    target = directory / f"m{rows}"
    target.mkdir(exist_ok=True)
    for name in ("runtime.pipeline.csv", "run.log", "program.sha256", "export.log"):
        shutil.copyfile(source / name, target / name)
    shutil.copytree(source / "icu", target / "icu", dirs_exist_ok=True)
    end = result["invocation"][1] + result["post_ready_to_download_end"]
    title = f"H3 S14896 FFN · request{index} · M{rows}"
    summary = dict(scope=title, status="passed", synthetic_input=True,
                   timing=dict(trace_end_exclusive=end), result=result, program=check)
    (target / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")
    subprocess.run(["node", "tools/pipeline_viewer/validate_runtime_csv.cjs", str(target)], check=True)
    parser = json.loads((target / "pipeline_parser_validation.json").read_bytes())
    if parser["sha256"] != check["pipeline"] or parser["trace_end_exclusive"] != end:
        raise ValueError("viewer CSV audit failed")
    # Bundle the actual CSV so file:// does not need to fetch a sibling file.
    html = viewer.read_text(encoding="utf8")
    a = html.index('atob("', html.index("parseInline({postMessage")) + len('atob("')
    html = html[:a] + base64.b64encode(raw).decode("ascii") + html[html.index('")', a):]
    html = html.replace("S320 balanced", title).replace("S320-balanced", f"H3-S14896-M{rows}")
    html = re.sub(r"batch.length !== \d+", f"batch.length !== {parser['patterns']}", html)
    html = re.sub(r"state.fullEnd !== \d+", f"state.fullEnd !== {end}", html)
    a = html.index('atob("', html.index("parseInline({postMessage")) + len('atob("')
    if "S320" in html or "<script src=" in html or base64.b64decode(html[a:html.index('")', a)]) != raw:
        raise ValueError("offline viewer data mismatch")
    (target / "viewer.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True, type=Path)
    p.add_argument("--viewer", required=True, type=Path)
    args = p.parse_args()
    measured = json.loads((args.device / "timing.json").read_bytes())
    verified = json.loads((args.device / "actual/verified.json").read_bytes())
    audit = json.loads((args.device / "audit.json").read_bytes())
    if not audit["reference_bitwise_equal"] or audit["output_sha256"] != verified["output_sha256"]:
        raise ValueError("full CPU comparison required")
    for request in (0, measured["requests"]-1):
        publish(args.device, args.viewer, Path(__file__).resolve().parent, request, measured, verified)
