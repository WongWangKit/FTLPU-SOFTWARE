"""CModel host options and device evidence shared by both tracing modes."""
from model_evidence import require
from row_timing import capacity


def simulation_options(hardware, environment, trace=None, threads=None):
    """Resolve explicit CLI options before the two safe host settings."""
    mode = trace if trace is not None else environment.get("FTLPU_PACKAGE_TRACE", "full")
    require(mode in ("full", "off"), "expected FTLPU_PACKAGE_TRACE=full or off")
    count = capacity(hardware)["mxms"]
    value = threads if threads is not None else environment.get("FTLPU_SIM_MXM_THREADS", min(count, 4))
    value = str(value)
    require(value.isascii() and value.isdecimal() and len(value) <= 10 and 1 <= int(value) <= count,
            f"expected 1 to {count} simulator MXM threads")
    return {"FTLPU_FILE_RUNNER_SXM_ARCHITECTURE": "fifo", "FTLPU_WEIGHT_DDR_LAYOUT": "AUTO",
            "FTLPU_SIM_MXM_THREADS": str(int(value)), "FTLPU_PACKAGE_TRACE": mode,
            "FTLPU_PACKAGE_TIMING": "1"}


def task_counters(log, *, task_count=None, session=None, single_result=False):
    """Verify the same handoff and execution contract in both trace modes."""
    completed = [line.split() for line in log.splitlines() if line.startswith("completed task ")]
    if session is not None:
        require(session["format"] == "row-session-v1" and len(session["calls"]) == task_count
                and task_count > 1, "invalid invocation count")
    require(completed and (task_count is None or len(completed) == task_count),
            "incomplete package execution")
    result = []
    for i, row in enumerate(completed):
        require(len(row) >= 6 and row[2] == str(i), f"invalid task execution {i}")
        counters = {}
        for field in row[3:]:
            key, _, value = field.partition("=")
            require(key and key not in counters and value.isdecimal(), "invalid execution counters")
            counters[key] = int(value)
        require(counters.get("host_operations") == counters.get("device_copies") == 0,
                f"unexpected operation in task {i}")
        if session is not None:
            # All counters are cumulative in ModelSession. A held input must
            # appear exactly once as an alias, never as a second host upload.
            uploads = sum(x["image"] <= i for x in session["uploads"])
            aliases = sum(x["to"] <= i for x in session["reuses"])
            require(counters.get("device_aliases") == aliases and counters.get("host_uploads") == uploads
                    and counters.get("host_downloads") == i+1, f"resident handoff mismatch at task {i}")
        elif i+1 < len(completed):
            require(counters.get("host_downloads") == 0, "host transfer before final task")
        elif single_result:
            require(counters.get("host_downloads") == 1, "missing terminal row result")
        result.append(counters)
    return result
