"""Shared Kernel ABI and SSA construction. No target placement decisions."""
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import torch

from .bundle import write_json


def tensor_type(shape, dtype):
    return "tensor<" + "x".join([*(str(n) for n in shape), dtype]) + ">"


class Bindings:
    def __init__(self, ep):
        self.data = {}
        self.operands = []
        self.placeholders = {}
        self.attributes = []
        nodes = [n for n in ep.graph.nodes if n.op == "placeholder"]
        specs = ep.graph_signature.input_specs
        if len(nodes) != len(specs):
            raise ValueError("placeholder/signature arity mismatch")
        for n, spec in zip(nodes, specs):
            if n.name != spec.arg.name:
                raise ValueError("graph_signature disagrees with placeholder")
            self.placeholders[n] = spec

    def tensor(self, ep, node, kind, dtype, shape):
        spec = self.placeholders.get(node)
        if spec is None or spec.kind.name != kind:
            raise ValueError(f"expected {kind} operand, found {node}")
        store = ep.state_dict if spec.target in ep.state_dict else ep.constants
        if spec.target not in store:
            raise ValueError(f"missing lifted tensor {spec.target}")
        value = store[spec.target].detach()
        if value.dtype != dtype or tuple(value.shape) != tuple(shape):
            raise ValueError(f"{spec.target}: expected {shape} {dtype}, got {value.shape} {value.dtype}")
        return value

    def record(self, role, nodes, shape, dtype, transform, value=None, **extra):
        sources = []
        for n in nodes:
            spec = self.placeholders[n]
            tensor = n.meta["val"]
            sources.append(dict(kind=spec.kind.name, name=spec.target or spec.arg.name,
                                shape=list(tensor.shape), dtype=str(tensor.dtype)))
        kind = sources[0]["kind"]
        if (kind == "USER_INPUT") != (value is None):
            raise ValueError(f"{role}: only runtime inputs may omit data")
        row = dict(kind=kind, index=len(self.operands), role=role, sources=sources,
                   type=tensor_type(shape, dtype), transform=transform, **extra)
        if value is not None:
            data = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            path = f"weights/{role}.bin"
            self.data[path] = data
            row.update(file=path, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        self.operands.append(row)


class KernelBuilder:
    def __init__(self, bindings):
        self.bindings = bindings
        self.types = {}
        self.origins = {}
        self.args = []
        self.lines = []

    def arg(self, name, node, shape, dtype, transform, value=None, **extra):
        self.bindings.record(name, [node], shape, dtype, transform, value, **extra)
        return self.declare(name, tensor_type(shape, dtype))

    def declare(self, name, ty):
        if name in self.types:
            raise ValueError(f"duplicate SSA definition {name}")
        self.types[name] = ty
        self.args.append(f"%{name}: {self.types[name]}")
        return name

    def emit(self, name, op, inputs, result, attrs=""):
        self.emit_results([name], op, inputs, [result], attrs)
        return name

    def emit_results(self, names, op, inputs, results, attrs=""):
        if not names or len(set(names)) != len(names) or any(n in self.types for n in names):
            raise ValueError(f"invalid SSA definitions {names}")
        operands = ", ".join("%" + s for s in inputs)
        sig = ", ".join(self.types[s] for s in inputs)
        lhs = ", ".join("%" + n for n in names)
        ty = results[0] if len(results) == 1 else "(" + ", ".join(results) + ")"
        self.types.update(zip(names, results, strict=True))
        self.lines.append(f' {lhs} = "ftlpu.kernel.{op}"({operands}) {{{attrs}}} : ({sig}) -> {ty}')

    def render(self, name, results, files=None, directory=None):
        types = [self.types[result] for result in results]
        returns = ", ".join("%" + result for result in results)
        ty = ", ".join(types)
        signature = ty if len(types) == 1 else f"({ty})"
        attrs = ""
        if files is not None:
            if len(files) != len(self.args):
                raise ValueError("expected one path per argument")
            attrs = (" attributes {ftlpu.logical_inputs = " + json.dumps(files, ensure_ascii=False)
                     + ", ftlpu.artifact_directory = " + json.dumps(directory, ensure_ascii=False) + "}")
        header = f"  func.func @{name}(" + ", ".join(self.args) + f") -> {signature}{attrs} {{"
        return "\n".join(["module {", header, *("   " + line for line in self.lines),
                          f"    return {returns} : {ty}", "  }", "}", ""])


def tool_path(path, tool):
    path = Path(path).resolve()
    if os.name != "nt" and str(tool).lower().endswith(".exe") and shutil.which("wslpath"):
        return subprocess.check_output(["wslpath", "-m", str(path)], text=True).strip()
    return path.as_posix()


def verify_kernel(source, tool=None):
    tool = tool or os.getenv("FTLPU_OPT") or shutil.which("ftlpu_opt")
    if not tool:
        raise ValueError("Kernel verification requires ftlpu_opt on PATH, FTLPU_OPT or --backend-tool")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.mlir"
        path.write_text(source, encoding="utf-8")
        cmd = [str(tool), "--input", tool_path(path, tool), "--pipeline", "ftlpu-verify-kernel",
               "--output", tool_path(Path(tmp) / "verified.mlir", tool)]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode or not (Path(tmp) / "verified.mlir").is_file():
            detail = result.stderr.decode("utf-8", errors="replace")
            loc = re.search(r'input\.mlir":(\d+):', detail)
            lines = source.splitlines()
            code = lines[int(loc[1]) - 1].strip() if loc and 0 < int(loc[1]) <= len(lines) else ""
            raise ValueError(f"Kernel verification failed at {code[:200]}: {detail[:1200]}")


class KernelModule:
    """Unbound, verified Kernel and its logical ABI. Runtime inputs stay replaceable."""

    def __init__(self, builder, boundary, results, outputs, tool, **metadata):
        self.builder = builder
        self.results = results
        self.name = {"qwen3_next_moe": "moe", "glm4_decoder": "glm_layer"}.get(boundary, boundary)
        self.source = builder.render(self.name, results)
        b = builder.bindings
        self.abi = dict(format="ftlpu.export-kernel.v2", boundary=boundary, operands=b.operands,
                        attributes=b.attributes, outputs=outputs, **metadata)
        verify_kernel(self.source, tool)

    def write(self, directory):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        for name in ("model.kernel.mlir", "bindings.json", "weights"):
            if (root / name).exists():
                raise FileExistsError(root / name)
        for name, data in self.builder.bindings.data.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
        mlir = root / "model.kernel.mlir"
        with mlir.open("x", encoding="utf-8") as f:
            f.write(self.source)
        write_json(root / "bindings.json", self.abi)
        return mlir

    def materialize_inputs(self, root, inputs, *, tool=None):
        """Validate bindings and return files in logical argument order."""
        root = Path(root)
        rows = self.abi["operands"]
        users = [r["sources"][0] for r in rows if r["kind"] == "USER_INPUT"]
        names = {s["name"] for s in users}
        if set(inputs) != names:
            raise ValueError(f"expected input names {sorted(names)}, got {sorted(inputs)}")
        for spec in users:
            value = inputs[spec["name"]]
            if list(value.shape) != spec["shape"] or str(value.dtype) != spec["dtype"]:
                raise ValueError(f'{spec["name"]}: input shape/dtype mismatch')
        files = []
        for row in rows:
            if "file" in row:
                path = root / row["file"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"bound weight mismatch: {row['role']}")
            else:
                spec = row["sources"][0]
                value = inputs[spec["name"]]
                if row["type"].endswith("xbf16>"):
                    value = value.bfloat16()
                path = root / f'runtime_arg{row["index"]}.bin'
                path.write_bytes(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            files.append(tool_path(path, tool))
        return files

    def bind(self, root, inputs, *, tool=None):
        """Materialize a separate invocation for the file-based compiler."""
        root = Path(root)
        files = self.materialize_inputs(root, inputs, tool=tool)
        path = root / "bound.kernel.mlir"
        path.write_text(self.builder.render(self.name, self.results, files, tool_path(root, tool)),
                        encoding="utf-8")
        return path
