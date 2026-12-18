"""Logical tensor mapping and integrity checks for a torch.export archive."""

from __future__ import annotations

import json
import hashlib
import re
from pathlib import Path

import numpy as np

DTYPES = {"f32": "float32", "f16": "float16", "bf16": "bfloat16", "f64": "float64",
          "i1": "bool", "i8": "int8", "ui8": "uint8", "i16": "int16",
          "i32": "int32", "i64": "int64"}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def tensor_spec(tensor) -> dict:
    if not hasattr(tensor, "shape") or not hasattr(tensor, "dtype"):
        raise ValueError("entry must use only tensor inputs and outputs")
    if any(type(dim) is not int for dim in tensor.shape):
        raise ValueError("dynamic shapes are not supported by bundle v2")
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")}


def capture_signature(exported, model=None) -> dict:
    # Some torch versions retain mutable ATen operations until functionalizing
    # the graph. Check that signature too so that the importer never
    # discards mutation outputs. Do not mistake an in-place local tensor
    # operation (e.g. mask construction) for a model-state mutation.
    if any(node.op == "call_function" and getattr(getattr(node.target, "_schema", None), "is_mutable", False)
           for node in exported.graph.nodes):
        functional = exported.run_decompositions({})
        if any(spec.kind.name != "USER_OUTPUT" for spec in functional.graph_signature.output_specs):
            raise ValueError("exporter cannot preserve implicit state/input mutation; "
                             "expose state as explicit tensor inputs/outputs in a thin wrapper")
    aliases = {}
    if model is not None:
        for name, value in list(model.named_parameters(remove_duplicate=False)) + list(
            model.named_buffers(remove_duplicate=False)
        ):
            aliases.setdefault(id(value), []).append(name)
    placeholders = {node.name: node for node in exported.graph.nodes if node.op == "placeholder"}
    inputs = []
    for spec in exported.graph_signature.input_specs:
        node = placeholders[spec.arg.name]
        item = {"kind": spec.kind.name, "name": spec.arg.name, "target": spec.target,
                **tensor_spec(node.meta["val"])}
        if item["kind"] not in ("USER_INPUT", "PARAMETER", "BUFFER", "CONSTANT_TENSOR"):
            raise ValueError(f"unsupported capture input kind: {item['kind']}")
        if item["kind"] != "USER_INPUT":
            if item["kind"] == "BUFFER":
                item["persistent"] = spec.persistent
            in_constants = item["kind"] == "CONSTANT_TENSOR" or (
                item["kind"] == "BUFFER" and item["persistent"] is False)
            states = exported.constants if in_constants else exported.state_dict
            value = states[spec.target]
            if tensor_spec(value) != {key: item[key] for key in ("shape", "dtype")}:
                raise ValueError(f"capture state signature mismatch: {spec.target}")
            item["hf_names"] = aliases.get(id(value), [])
        inputs.append(item)
    nodes = {node.name: node for node in exported.graph.nodes}
    outputs = []
    for spec in exported.graph_signature.output_specs:
        # Silently losing BUFFER_MUTATION outputs
        # would change state semantics. A wrapper can expose state as tensors.
        if spec.kind.name != "USER_OUTPUT":
            raise ValueError(f"exporter cannot preserve {spec.kind.name}; expose state as "
                             "explicit tensor inputs/outputs in a thin wrapper")
        outputs.append({"kind": spec.kind.name, "name": spec.arg.name,
                        **tensor_spec(nodes[spec.arg.name].meta["val"])})
    return {"inputs": inputs, "outputs": outputs,
            "input_pytree": str(exported.call_spec.in_spec),
            "output_pytree": str(exported.call_spec.out_spec)}


def _close(text: str, start: int, left="(", right=")") -> int:
    depth = 0
    for index in range(start, len(text)):
        if text[index] == left:
            depth += 1
        elif text[index] == right:
            depth -= 1
            if depth == 0:
                return index
    raise ValueError("unbalanced IR signature")


def _split(text: str) -> list[str]:
    parts, start, depth = [], 0, 0
    for index, char in enumerate(text):
        if char in "(<{[":
            depth += 1
        elif char in ")>}]":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    if text[start:].strip():
        parts.append(text[start:].strip())
    return parts


def _ir_tensor(text: str) -> dict:
    match = re.match(r"tensor<([0-9]+x)*([a-z][a-z0-9]*)>", text)
    if not match or match[2] not in DTYPES:
        raise ValueError(f"unsupported IR signature type: {text}")
    fields = match[0][7:-1].split("x")
    return {"shape": [int(dim) for dim in fields[:-1]], "dtype": DTYPES[fields[-1]]}


def ir_signature(text: str) -> dict:
    entries = list(re.finditer(r"func\.func\s+(?:(public|private)\s+)?@([\w.$-]+)\s*\(", text))
    public = [entry for entry in entries if entry[1] != "private"]
    if len(public) != 1:
        raise ValueError("expected exactly one public MLIR entry function")
    entry = public[0]
    begin = entry.end() - 1
    end = _close(text, begin)
    arguments = []
    for part in _split(text[begin + 1:end]):
        match = re.match(r"%[\w.$-]+\s*:\s*(.*)", part, re.S)
        if not match:
            raise ValueError(f"unsupported IR argument: {part}")
        arguments.append(_ir_tensor(match[1]))
    rest = text[end + 1:].lstrip()
    results = []
    if rest.startswith("->"):
        rest = rest[2:].lstrip()
        if rest.startswith("("):
            results = [_ir_tensor(part) for part in _split(rest[1:_close(rest, 0)])]
        else:
            results = [_ir_tensor(rest)]
    return {"name": entry[2], "inputs": arguments, "outputs": results}


def _file(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"artifact path escapes bundle: {relative}")
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"missing or empty artifact: {relative}")
    return path


def _array_spec(path: Path, expected_dtype=None) -> dict:
    # np.load reads the native NPY header and mmaps payloads. No second full
    # read of the HF-loaded checkpoint, and no custom tensor format parser.
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    if expected_dtype == "bfloat16" and value.dtype.kind == "V" and value.dtype.itemsize == 2:
        return {"shape": list(value.shape), "dtype": "bfloat16",
                "storage_dtype": str(value.dtype), "encoding": "bfloat16_bits"}
    return {"shape": list(value.shape), "dtype": str(value.dtype)}


def _signature(spec: dict) -> dict:
    if spec.get("dynamic_dims") or any(type(dim) is not int for dim in spec["shape"]):
        raise ValueError("dynamic exporter signatures are unsupported in bundle v2")
    return {"shape": spec["shape"], "dtype": spec["dtype"]}


def archive_index(root: Path, capture: dict, configured_inputs: list[dict]) -> dict:
    archive = _file(root, "capture.pt2")
    if not archive.stat().st_size:
        raise ValueError("empty torch.export archive")
    inputs = capture["inputs"]
    if len({item["name"] for item in inputs}) != len(inputs):
        raise ValueError("duplicate input in capture signature")
    users = [item for item in inputs if item["kind"] == "USER_INPUT"]
    if [_signature(x) for x in users] != [_signature(x) for x in configured_inputs]:
        raise ValueError("configured input shape/dtype differs from capture")
    if not capture["outputs"] or any(item["kind"] != "USER_OUTPUT" for item in capture["outputs"]):
        raise ValueError("expected explicit tensor outputs")
    tensors, constants = [], []
    for position, item in enumerate(inputs):
        if item["kind"] == "USER_INPUT":
            continue
        if item["kind"] not in ("PARAMETER", "BUFFER", "CONSTANT_TENSOR") or not item.get("target"):
            raise ValueError("missing lifted tensor target")
        dest = constants if item["kind"] == "CONSTANT_TENSOR" else tensors
        dest.append(dict(item, position=position))
    return {"capture_archive": "capture.pt2", "archive_sha256": _sha256(archive),
            "signature_sha256": _sha256(_file(root, "capture_signature.json")),
            "tensors": tensors, "constants": constants,
            "functions": [{"name": "forward", "arguments": users, "outputs": capture["outputs"]}]}


def create_manifest(root: Path, config: dict, capture: dict, source: dict,
                    versions: dict, numerics: dict) -> dict:
    manifest = {"schema": "ftlpu.frontend.bundle", "schema_version": 2,
                "exporter": config["exporter"], "model_source": source,
                "configuration": config, "tool_versions": versions, "numerics": numerics,
                "validation_scope": "torch.export archive, static capture signature and lifted tensor mapping",
                "capture_signature": "capture_signature.json",
                "capture_graph": "capture_graph.txt", **archive_index(root, capture, config["inputs"])}
    write_json(root / "manifest.json", manifest)
    return manifest


def validate_bundle(root: Path) -> dict:
    root = Path(root)
    manifest = json.loads(_file(root, "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != "ftlpu.frontend.bundle" or manifest["schema_version"] != 2:
        raise ValueError("unsupported bundle manifest version")
    capture = json.loads(_file(root, manifest["capture_signature"]).read_text(encoding="utf-8"))
    _file(root, manifest["capture_graph"])
    actual = archive_index(root, capture, manifest["configuration"]["inputs"])
    for key, value in actual.items():
        if manifest[key] != value:
            raise ValueError(f"manifest {key} differs from the exported archive and capture signature")
    if "backend_profile" in manifest:
        if "capture_archive" in manifest:
            _file(root, manifest["capture_archive"])
        profile = json.loads(_file(root, manifest["backend_profile"]).read_text(encoding="utf-8"))
        captures = {item["target"]: item for item in capture["inputs"] if item["kind"] != "USER_INPUT"}
        for role, description in profile["roles"].items():
            if description["target"] not in captures:
                raise ValueError(f"profile role {role} is absent from captured state")
        for relative in manifest.get("profile_evidence", []):
            _file(root, relative)
    for item in manifest.get("validation_inputs", []):
        if _signature(_array_spec(_file(root, item["file"]), item["dtype"])) != _signature(item):
            raise ValueError(f"saved validation input shape/dtype mismatch: {item['file']}")
    if "input_provenance" in manifest:
        _file(root, manifest["input_provenance"])
    seal_path = root / "bundle_checksums.json"
    if seal_path.exists():
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
        if seal.get("schema") != "ftlpu.frontend.bundle.integrity" or seal.get("schema_version") != 1:
            raise ValueError("unsupported bundle integrity record")
        required = _sealed_files(manifest, seal["verification"])
        if set(seal["files"]) != required:
            raise ValueError("bundle integrity record does not cover all artifacts")
        for relative, digest in seal["files"].items():
            if _sha256(_file(root, relative)) != digest:
                raise ValueError(f"bundle checksum mismatch: {relative}")
    return manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sealed_files(manifest: dict, verification: dict) -> set[str]:
    paths = {"manifest.json", "configuration.json", manifest["capture_signature"], manifest["capture_graph"]}
    paths.update(item["file"] for item in verification["reference_outputs"])
    paths.update(item["file"] for item in verification.get("actual_outputs", []))
    if "backend_profile" in manifest:
        paths.add(manifest["backend_profile"])
    if "capture_archive" in manifest:
        paths.add(manifest["capture_archive"])
    if "input_provenance" in manifest:
        paths.add(manifest["input_provenance"])
    paths.update(item["file"] for item in manifest.get("validation_inputs", []))
    paths.update(manifest.get("profile_evidence", []))
    return paths


def seal_bundle(root: Path) -> None:
    """Record content integrity after actual serialized numerical validation.

    This is a checksum file for one artifact, not an export cache. Saved graph,
    parameters and reference outputs can then be reused without HF/capture.
    """
    manifest = validate_bundle(root)
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    verification = report.get("numerical_verification", {})
    if verification.get("status") != "passed" or not verification.get("reference_outputs"):
        raise ValueError("cannot seal a bundle without serialized numerical verification and references")
    paths = _sealed_files(manifest, verification)
    write_json(root / "bundle_checksums.json", {
        "schema": "ftlpu.frontend.bundle.integrity", "schema_version": 1,
        "verification": verification, "files": {name: _sha256(_file(root, name)) for name in sorted(paths)},
    })
