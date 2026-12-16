"""Validate evidence from existing numerical harnesses. No model arithmetic."""
import csv
import math
import re
from pathlib import Path


class MissingEvidence(RuntimeError):
    """Execution did not supply enough evidence to claim a pass."""


def require(ok, reason):
    if not ok:
        raise MissingEvidence(reason)


def checked_file(path, since=0):
    require(path.is_file() and path.stat().st_size > 0, f"missing or empty file: {path}")
    require(path.stat().st_mtime_ns >= since, f"stale artifact: {path}")
    return path


def trace(path, since=0):
    checked_file(path, since)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream), None)
    require(row and row.get("resource") and str(row.get("start", "")).isdigit()
            and str(row.get("end", "")).isdigit() and int(row["end"]) > int(row["start"]),
            f"missing runtime events: {path}")


def icu(index, since=0):
    checked_file(index, since)
    active = 0
    with index.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("active", "1") in ("0", "false"):
                continue
            name = row.get("file", "")
            require(name and Path(name).name == name and name.endswith(".csv"), f"invalid ICU index: {index}")
            program = checked_file(index.parent/name, since)
            with program.open(encoding="utf-8-sig", newline="") as op:
                instruction = next(csv.DictReader(line for line in op if not line.startswith("#")), None)
                require(instruction and instruction.get("opcode"), f"no ICU instruction: {program}")
            active += 1
    require(active, f"no active ICU program: {index}")
    return active


def measured(obj):
    """Require finite comparison data, not just a status, seed or cycle count."""
    if isinstance(obj, list):
        return any(measured(x) for x in obj)
    if not isinstance(obj, dict):
        return False
    for k, v in obj.items():
        if type(v) in (int, float) and re.search(
                r"(error|max_abs|mean_abs|relative_l2|nrmse|rmse|cosine|mismatches|mae)$", k):
            if math.isfinite(v):
                return True
        if measured(v):
            return True
    return False


def validate_numbers(obj):
    if isinstance(obj, dict):
        require(obj.get("finite", True) is not False, "backend reported non-finite values")
    if isinstance(obj, (list, dict)):
        for x in (obj.values() if isinstance(obj, dict) else obj):
            validate_numbers(x)
    elif isinstance(obj, float):
        require(math.isfinite(obj), "non-finite metric")


def finite_json(obj):
    """Keep rejected values visible without producing invalid JSON for consumers."""
    if isinstance(obj, dict):
        return {k:finite_json(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [finite_json(v) for v in obj]
    return str(obj) if isinstance(obj,float) and not math.isfinite(obj) else obj


def log_metrics(text):
    return {k: float(v) for k, v in re.findall(
        r"\b(\w*max_error|mean_error|mae|rmse|p99|mismatches|values|byte_mismatches)\s*=\s*([^\s,]+)", text)}


def qwen_evidence(text, decode):
    """The harness checks thresholds. For decode the prefix must not dilute new KV."""
    def summary(marker):
        lines = [line for line in text.splitlines() if marker in line]
        require(lines, f"missing {marker}")
        values = log_metrics(lines[-1])
        if count := re.search(r"\btokens=(\d+)\b",lines[-1]):
            values["tokens"] = int(count.group(1))
        validate_numbers(values)
        return values

    hidden = summary("Qwen decoder numerical summary:")
    require(hidden.get("values") == 1536*(1 if decode else 32) and "max_error" in hidden and "mismatches" in hidden,
            "missing hidden output comparison")
    states = {}
    for name in ("key_cache", "value_cache"):
        label = "layers.0." + name
        if decode:
            prefix = summary("Qwen decode KV prefix summary: name=" + label + " ")
            require(prefix.get("tokens") == 32, f"{name}: expected past32")
            require(prefix.get("byte_mismatches") == 0, f"{name}: persistent prefix changed")
            label += ".current"
        values = summary("Qwen KV state summary: name=" + label + " ")
        require(values.get("values") == 256*(1 if decode else 32) and "mismatches" in values and "max_error" in values,
                f"missing {label} state comparison")
        if decode:
            values["prefix"] = prefix
            # Mirror require_kv_state_matches. The C++ harness remains authoritative.
            require(values["mismatches"] / values["values"] <= 0.001, f"{name}: current KV mismatch")
        states[name] = values
    return hidden, states


def validate_output(report, out, since):
    model, suite = report["model"], report["suite"]
    require(report["runtime_attempted"], "no runtime phase")
    if model == "qwen2_5_1_5b":
        log = checked_file(out/("decode.runner.log" if suite == "decode" else "cmodel.runner.log"), since)
        report["metrics"], report["state_metrics"] = qwen_evidence(
            log.read_text(encoding="utf-8", errors="replace"), suite == "decode")
    if report.get("cases"):
        for case in report["cases"]:
            validate_numbers(case["metrics"])
            require(measured(case["metrics"]), "missing graph comparison metrics")
        return True
    families = report.get("native_metric_families", {})
    validate_numbers(families)
    for native in report.get("native_reports", {}).values():
        require(native.get("numeric_passed", True) is True, "backend numerical result was negative")
    if not report.get("metrics"):
        for phase in report["phases"]:
            if phase["phase"] in ("cmodel", "synthetic", "official", "resident"):
                path = out / (phase["phase"]+".runner.log")
                if path.is_file() and path.stat().st_mtime_ns >= since:
                    report["metrics"] = log_metrics(path.read_text(encoding="utf8", errors="replace"))
    metrics = report.get("metrics", {})
    validate_numbers(metrics)
    require(measured(metrics), "missing numerical comparison metrics")
    if model == "qwen3_5_0_8b":
        require(all(measured(metrics.get(k)) for k in ("output", "recurrent_state", "conv_state")),
                "missing output, recurrent_state or conv_state comparison")
        return True
    if model == "qwen2_5_1_5b":
        return True
    # Older dense harnesses compare hidden only. Never infer KV from hidden success.
    return any(all(measured(state.get(k)) for k in ("key_cache","value_cache"))
               for state in (v.get("state_metrics", {}) for v in families.values())
               if isinstance(state, dict))
