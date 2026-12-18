"""Archive torch.export graphs, emitting Kernel IR for supported static graphs."""

from pathlib import Path

from .bundle import DTYPES, write_json
from .tensor_io import numpy_tensor


def kernel_source(exported, capture):
    """Return None for graphs requiring a model-specific importer."""
    from kernel_ir import Graph, Value
    from torch.fx import Node

    graph = Graph()
    types = {value: key for key, value in DTYPES.items()}
    specs = {spec["name"]: spec for spec in capture["inputs"]}
    values = {}
    for node in exported.graph.nodes:
        if node.op == "placeholder":
            spec = specs[node.name]
            if spec["dtype"] not in types or any(i <= 0 for i in spec["shape"]):
                return None
            values[node] = graph.arg(*spec["shape"], dtype=types[spec["dtype"]])
            continue
        if node.op == "output":
            outputs = node.args[0]
            if not isinstance(outputs, (list, tuple)) or len(outputs) != 1 or outputs[0] not in values:
                return None
            result = values[outputs[0]]
            expected, = capture["outputs"]
            if (result.dtype != types.get(expected["dtype"])
                    or result.shape != tuple(expected["shape"])):
                return None
            return graph.module("forward", result)
        if node.op != "call_function" or node.kwargs:
            return None
        # Bind ATen operands only. The HF importers share Graph's projection,
        # reshape, bias and activation semantics. Never emit a partial graph.
        args = tuple(values[arg] if isinstance(arg, Node) else arg for arg in node.args)
        match str(node.target), args:
            case "aten.silu.default", (Value() as x,):
                result = graph.swish(x)
            case ("aten.mul.Tensor" | "aten.add.Tensor") as op, (Value() as x, Value() as rhs):
                if rhs.shape != x.shape or rhs.dtype != x.dtype:
                    return None
                result = graph.elem(x, rhs, "multiply" if op == "aten.mul.Tensor" else "add")
            case ("aten.linear.default" | "aten.mm.default" | "aten.matmul.default") as op, (
                    Value() as x, Value() as w, *extra):
                linear = op == "aten.linear.default"
                if extra and (not linear or len(extra) != 1):
                    return None
                bias = extra[0] if extra else None
                if bias is not None and not isinstance(bias, Value):
                    return None
                if len(x.shape) < 2 or len(w.shape) != 2 or x.dtype != w.dtype:
                    return None
                result = graph.matmul(x, w, dtype=x.dtype, transpose_rhs=linear, bias=bias)
            case _:
                return None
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
