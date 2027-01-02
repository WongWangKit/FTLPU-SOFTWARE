"""Checkpoint a complete row launch, including all tasks in a resident session.

Only import a trusted, local result into a new run. C++ must bind the complete
request again. Nothing from the old directory determines a path or command.
"""
import hashlib
import json
from pathlib import Path
import shutil


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    _require(path.is_file() and path.resolve() == path, f"missing or indirect row evidence {path}")
    h = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _publish(path, payload):
    pending = path.with_suffix(".partial")
    with pending.open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
    pending.rename(path)


def begin(out, previous, bundle, target, tools, dispatch, output_starts):
    """A partial selection cannot restore part of a larger resident session."""
    contract = {
        "format": "ftlpu-row-run-v1",
        "kernel": _sha(bundle/"model.kernel.mlir"),
        "program": _sha(bundle/"row_program.json"),
        "target": _sha(target),
        "tools": {key: _sha(Path(value).resolve()) for key, value in tools.items()},
        "dispatch": [list(entry) for entry in dispatch],
        "selection": output_starts,
    }
    name = "row_run.json"
    if previous is not None:
        _require(previous.is_dir() and previous != out
                 and not out.is_relative_to(previous) and not previous.is_relative_to(out),
                 "previous and new row directories must be separate")
        _require((previous/name).is_file() and (previous/name).resolve() == previous/name and
                 json.loads((previous/name).read_bytes()) == contract,
                 "row run changed: check programs, tools, selection and target")
    _publish(out/name, contract)
    return _sha(out/name)


def signature(run_id, stage, calls, tasks):
    """Use bound contents, never a transient compiler path."""
    _require(calls and len(calls) == len(tasks), "empty or incomplete launch")
    result = []
    for child, task in zip(calls, tasks, strict=True):
        request = task["package_sha256"] + "".join(task["physical_sha256"])
        _require(hashlib.sha256(request.encode()).hexdigest() == task["request_sha256"],
                 "invalid physical request digest")
        fields = {key: value for key, value in task.items() if key not in ("package", "inputs")}
        binding = child/"binding.json"
        result.append({"launch": fields, "binding": _sha(binding) if binding.exists() else None})
    return {"run": run_id, "calls": result,
            "session": _sha(stage/"row_session.json") if len(calls) > 1 else None}


def _sources(stage, results, tasks):
    for name in ("runtime.pipeline.csv", "package.log"):
        yield name, stage/name
    for j, task in enumerate(tasks):
        yield f"output{j}.bin", results/str(task["call"])/"output0.bin"
        folder = stage/f"task{j}"
        yield f"task{j}/actual.runtime.ftlpu", folder/"actual.runtime.ftlpu"
        pre = folder/"actual.pre_execution"
        if pre.exists():
            _require(pre.is_dir() and pre.resolve() == pre, "indirect input program directory")
            files = sorted(pre.glob("*.ftlpu"))
            _require({p.name for p in files} == {f"pre_execution_{i}.ftlpu" for i in range(len(files))},
                     "invalid input program sequence")
            for p in files:
                yield f"task{j}/actual.pre_execution/{p.name}", p


def restore(previous, stage, tasks, expected):
    """Only a completed, byte-identical launch can bypass a new simulation."""
    if previous is None:
        return None
    old = previous/stage.name
    seal = old/"row_checkpoint.json"
    if not seal.exists():
        return None
    _require(seal.is_file() and seal.resolve() == seal, "invalid row checkpoint path")
    checkpoint = json.loads(seal.read_bytes())
    _require(checkpoint["format"] == "ftlpu-row-checkpoint-v1" and
             checkpoint["signature"] == expected, "changed row binding")
    files = dict(_sources(old, previous/"results", tasks))
    _require(set(files) == set(checkpoint["files"]), "incomplete row evidence")
    for name, src in files.items():
        dest = stage/name
        _require(_sha(src) == checkpoint["files"][name] and not dest.exists(),
                 f"row execution changed: {name}")
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dest)
        _require(_sha(dest) == checkpoint["files"][name], f"copy changed: {name}")
    return checkpoint


def finish(stage, results, tasks, current, summary, reused):
    """Commit last. Re-exported ICU, counters and windows must match exactly."""
    # File names come from the current tasks and never from the checkpoint.
    files = {name: _sha(p) for name, p in _sources(stage, results, tasks)}
    record = {"format": "ftlpu-row-checkpoint-v1", "signature": current,
              "files": files, "summary": summary}
    if reused is not None:
        _require(record == reused, "replayed timing, ICU or outputs differ")
    _publish(stage/"row_checkpoint.json", record)
