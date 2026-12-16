"""Read optional machine-local diagnostics. Never modify regression gate results."""
from pathlib import Path
import hashlib
import json


def attach(plan, root, directory, contract, pipeline_link):
    manifest = directory / "local_checks.json"
    if not plan or not manifest.is_file():
        return
    try:
        raw = json.loads(manifest.read_text(encoding="utf8"))
        if raw.get("plan_hash") != contract or raw.get("schema") != 1:
            return
        by_id = {r["id"]: r for r in plan["core"]}
        pending = {}
        root = root.resolve()
        def local(value):
            if not value or not isinstance(value, str) or Path(value).is_absolute():
                return None
            p = (root / value).resolve()
            if p.is_relative_to(root / "results") or p.is_relative_to(directory.resolve()):
                return p if p.is_file() else None
            return None
        for r in raw["checks"]:
            entry = by_id.get(r["id"])
            if not entry or entry["profile"] != r["profile"]:
                continue
            if r["state"] not in ("ok", "error", "pending", "deferred"):
                continue
            row = {k: str(r.get(k,"")) for k in ("name","scope","state","reason","command","config","detail")}
            proof = local(r.get("evidence"))
            if proof:
                row["evidence"] = proof.relative_to(root).as_posix()
            trace, icu = local(r.get("trace")), local(r.get("icu"))
            if trace and trace.suffix == ".csv" and trace.stat().st_size:
                row["pipeline"] = pipeline_link(trace)
            if icu and icu.stat().st_size:
                row["icu"] = icu.relative_to(root).as_posix()
            if row["state"] in ("ok","error"):
                intact = (proof and proof.stat().st_size and proof.stat().st_size < 32*1024*1024
                          and hashlib.sha256(proof.read_bytes()).hexdigest() == r.get("sha256"))
                if not intact or (row["state"] == "ok" and not (row.get("pipeline") and row.get("icu"))):
                    row.update(state="pending", reason="本机证据缺失或已变动，请复核")
            pending.setdefault(entry["id"], []).append(row)
        if pending:
            plan["batch"] = str(raw["label"])
            for ident, rows in pending.items():
                by_id[ident]["local"] = rows
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
        print(f"Local checks ignored ({exc})")
