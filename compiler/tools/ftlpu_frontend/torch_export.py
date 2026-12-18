"""Archive torch.export graphs, emitting Kernel IR for supported static graphs."""

from pathlib import Path

from .bundle import DTYPES, write_json
from .tensor_io import numpy_tensor


def kernel_source(exported, capture):
    """Return None for graphs requiring a model-specific importer."""
    from math import prod
    from kernel_ir import Graph

    graph = Graph()
    types = {value: key for key, value in DTYPES.items()}
    specs = {spec["name"]: spec for spec in capture["inputs"]}
    values = {}
    for node in exported.graph.nodes:
        if node.op == "placeholder":
            spec = specs[node.name]
            if spec["dtype"] not in types:
                return None
            values[node] = graph.arg(*spec["shape"], dtype=types[spec["dtype"]])
            continue
        if node.op == "output":
            outputs = node.args[0]
            if not isinstance(outputs, (list, tuple)) or len(outputs) != 1 or outputs[0] not in values:
                return None
            return graph.module("forward", values[outputs[0]])
        if node.op != "call_function" or node.kwargs:
            return None
        op = str(node.target)
        if op not in {"aten.linear.default", "aten.matmul.default", "aten.mm.default",
                      "aten.silu.default", "aten.mul.Tensor", "aten.add.Tensor"}:
            return None
        x = values[node.args[0]]
        if op == "aten.silu.default":
            result = graph.emit("swish", [x], x.shape, x.dtype)
        elif op in ("aten.mul.Tensor", "aten.add.Tensor"):
            if len(node.args) != 2 or node.args[1] not in values:
                return None
            rhs = values[node.args[1]]
            if rhs.shape != x.shape or rhs.dtype != x.dtype:
                return None
            result = graph.elem(x, rhs, "multiply" if op == "aten.mul.Tensor" else "add")
        else:
            weight = values[node.args[1]]
            if len(weight.shape) != 2 or len(x.shape) < 2 or x.dtype != weight.dtype:
                return None
            if op == "aten.linear.default":
                weight = graph.emit("transpose", [weight], weight.shape[::-1], weight.dtype,
                                    "permutation = array<i64: 1, 0>")
            original = x.shape
            if len(original) > 2:
                x = graph.emit("reshape", [x], (prod(original[:-1]), original[-1]), x.dtype)
            result = graph.matmul(x, weight, dtype=x.dtype)
            if len(node.args) == 3 and node.args[2] is not None:
                result = graph.emit("bias_add", [result, values[node.args[2]]], result.shape, x.dtype)
            if len(original) > 2:
                result = graph.emit("reshape", [result], (*original[:-1], result.shape[-1]), x.dtype)
        values[node] = result
    return None


def save_program(exported, output: Path, capture):
    import numpy as np
    import torch

    functions = output / "functions"
    functions.mkdir()
    data = output / "data"
    data.mkdir()
    locations = []
    user = 0
    for spec in capture["inputs"]:
        if spec["kind"] == "USER_INPUT":
            locations.append({"type_": "input_arg", "position": user})
            user += 1
            continue
        name = spec["target"]
        path = (data / name).resolve()
        if not path.is_relative_to(data.resolve()):
            raise ValueError("invalid captured state path")
        state = exported.constants if (spec["kind"] == "CONSTANT_TENSOR" or
                                       spec.get("persistent") is False) else exported.state_dict
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.save(stream, numpy_tensor(state[name]), allow_pickle=False)
        locations.append({"type_": "parameter", "name": name})
    # Functionalization drops non-serializable Python helpers in HF captures.
    torch.export.save(exported.run_decompositions({}), functions / "forward.pt2")
    source = kernel_source(exported, capture)
    if source is not None:
        (functions / "forward.mlir").write_text(source, encoding="utf-8")
    write_json(functions / "forward.meta", {
        "name": "forward", "format": "torch.export", "kernel": source is not None,
        "input_signature": capture["inputs"], "output_signature": capture["outputs"],
        "input_pytree_spec": capture["input_pytree"], "output_pytree_spec": capture["output_pytree"],
        "input_locations": locations,
    })


def load_saved_program(root, manifest=None):
    import torch
    if manifest is not None and manifest["schema_version"] == 2:
        return torch.export.load(root / manifest["capture_archive"]).module()
    return torch.export.load(Path(root) / "functions" / "forward.pt2").module()
