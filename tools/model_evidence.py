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


def device_bindings(out, digest):
    """Hash the ordered payloads the stage runner will actually read."""
    listing = checked_file(out / "inputs.txt")
    paths = listing.read_text(encoding="utf8").splitlines()
    require(paths and all(paths), "missing device inputs")
    return dict(manifest=digest(listing), files=[digest(checked_file(out / name)) for name in paths])


def trace(path, since=0):
    checked_file(path, since)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        count = 0
        for row in rows:
            start, end = row.get("start") or "", row.get("end") or ""
            if not ((row.get("resource") or "").strip() and start.isdecimal() and
                    end.isdecimal() and int(start) < int(end) and None not in row and None not in row.values()):
                raise MissingEvidence(f"invalid runtime event: {path}:{rows.line_num}")
            for dim in ("inner", "outer"):
                if dim + "_count" in row:
                    size = row[dim + "_count"]
                    interval = row.get(dim + "_interval", "")
                    require(size.isdecimal() and int(size) > 0 and interval.isdecimal(),
                            f"invalid repetition: {path}:{rows.line_num}")
            count += 1
        require(count, f"missing runtime events: {path}")


def icu(index, since=0, *, target=None):
    checked_file(index, since)
    active = 0
    with index.open(encoding="utf-8-sig", newline="") as stream:
        seen = set()
        for row in csv.DictReader(stream, strict=True):
            require(row.get("active", "1") in ("0", "false", "1", "true"), f"invalid active flag: {index}")
            if row.get("active", "1") in ("0", "false"):
                continue
            name = row.get("file", "")
            require(name and Path(name).name == name and name.endswith(".csv"), f"invalid ICU index: {index}")
            require(name not in seen, f"duplicate active ICU program: {name}")
            seen.add(name)
            program = checked_file(index.parent/name, since)
            with program.open(encoding="utf-8-sig", newline="") as op:
                if target is not None:
                    require(op.readline().strip() == f"# target={target}", f"wrong ICU target: {program}")
                instructions = csv.DictReader((line for line in op if not line.startswith("#")), strict=True)
                count = 0
                for instruction in instructions:
                    if not (instruction.get("opcode") or "").strip() or None in instruction or None in instruction.values():
                        raise MissingEvidence(f"invalid ICU instruction: {program}:{instructions.line_num}")
                    if "start_cycle" in instruction or "end_cycle" in instruction:
                        start, end = instruction.get("start_cycle", ""), instruction.get("end_cycle", "")
                        require(start.isdecimal() and end.isdecimal() and int(start) <= int(end),
                                f"invalid ICU cycles: {program}:{instructions.line_num}")
                    count += 1
                require(count, f"no ICU instruction: {program}")
                if "coarse_instructions" in row:
                    require(str(count) == row["coarse_instructions"], f"wrong instruction count: {program}")
            active += 1
    require(active, f"no active ICU program: {index}")
    return active


def runtime_metrics(directory):
    counters = dict(re.findall(r"\b([a-z_]+)=(\d+)\b",
                               (directory / "compiled_stage_file_runner.log").read_text()))
    metrics = {key: int(counters[key]) for key in (
        "cycles", "host_operations", "weight_page_runtime_wait_cycles",
        "weight_page_prefetches", "weight_page_prefetch_bytes", "execution_epochs")}
    for key in ("ddr_peak_bytes_per_second", "lpu_clock_hz", "imem_reload_cycles", "imem_reload_count"):
        if key in counters:
            metrics[key] = int(counters[key])
    labels = {"C2C.HostInput": "input_cycles", "Session.Invocation": "invocation_cycles",
              "C2C.HostOutput": "diagnostic_readback_cycles"}
    with (directory / "runtime.pipeline.csv").open(newline="") as trace:
        end = 0
        for event in csv.DictReader(trace):
            stop = int(event["end"])
            end = max(end, stop)
            label = labels.get(event["resource"])
            if label:
                metrics[label] = metrics.get(label, 0) + stop - int(event["start"])
            if event["resource"] == "Session.Invocation":
                metrics["output_ready_cycle"] = max(metrics.get("output_ready_cycle", 0), stop)
    metrics["total_cycles_including_readback"] = end
    return metrics


def check_device(stats):
    host = stats.get("host_operations")
    require(type(host) in (str, int) and str(host) == "0", "missing or nonzero host_operations")


def check_qwen25_native(metrics, tokens):
    """Check the current writes separately from the unchanged cache prefix."""
    require(tokens in (1, 32), "unexpected Qwen2.5 invocation size")
    validate_numbers(metrics)
    check_device(metrics)
    states = metrics.get("state_metrics")
    require(isinstance(states, dict), "missing Qwen2.5 cache comparisons")
    for name in ("hidden", "key_cache", "value_cache"):
        values = metrics.get("metrics") if name == "hidden" else states.get(name)
        count = tokens * (1536 if name == "hidden" else 256)
        require(isinstance(values, dict) and values.get("values") == count
                and type(values.get("mismatches")) is int and 0 <= values["mismatches"] <= .001 * count
                and type(values.get("mae")) in (float, int) and 0 <= values["mae"] <= .075
                and type(values.get("max_error")) in (float, int) and 0 <= values["max_error"] <= 32,
                f"invalid {name} comparison")
        if name == "hidden":
            require(type(values.get("p99")) in (float, int) and 0 <= values["p99"] <= .5,
                    "invalid hidden p99")
            continue
        require(values.get("native_bit_mismatches") == 0 and values.get("tail_nonzero_words") == 0,
                f"inexact native {name} or changed unused words")
        if tokens == 1:
            prefix = values.get("prefix")
            require(isinstance(prefix, dict) and prefix.get("tokens") == 32
                    and prefix.get("byte_mismatches") == 0, f"missing or changed {name} prefix")


def check_comparisons(metrics, required, *, error, limit, cosine, inclusive=False):
    """Use caller-owned limits, never those supplied by a result file."""
    validate_numbers(metrics)
    require(isinstance(metrics, dict) and required <= metrics.keys(), "missing required output or state")
    for name, row in metrics.items():
        require(isinstance(row, dict), f"invalid comparison: {name}")
        err, cos = row.get(error), row.get("cosine")
        require(type(err) in (int, float) and type(cos) in (int, float)
                and err >= 0 and cos <= 1.000001 and
                ((err <= limit and cos >= cosine) if inclusive else (err < limit and cos > cosine)),
                f"out of tolerance or missing comparison: {name} {error}={err} cosine={cos}")


def check_pre_moe(metrics):
    check_comparisons(metrics, {"moe_input", "kv_state"}, error="relative_l2", limit=.01, cosine=.9999)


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
