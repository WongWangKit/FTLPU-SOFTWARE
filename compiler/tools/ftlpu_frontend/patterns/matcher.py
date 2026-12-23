"""ATen dataflow patterns for the supported, static prefill boundaries."""
from dataclasses import dataclass
import operator

import torch
from torch.fx import Node


def checked_metadata_assert(node):
    """Only consume side-effect-free guards proved by the captured tensor metadata."""
    if node.target != torch.ops.aten._assert_tensor_metadata.default:
        return False
    if node.users or len(node.args) != 1 or not isinstance(node.args[0], Node):
        raise ValueError(f"{node.name}: unsupported tensor metadata assertion")
    tensor = node.args[0].meta.get("val")
    if not isinstance(tensor, torch.Tensor) or any(
        key not in ("dtype", "device", "layout") or getattr(tensor, key) != value
        for key, value in node.kwargs.items()
    ):
        raise ValueError(f"{node.name}: unverified tensor metadata {node.kwargs}")
    return True


@dataclass(frozen=True)
class Var:
    role: str


@dataclass(eq=False)
class Call:
    target: object
    args: tuple
    kwargs: dict


def op(overload, *args, **kwargs):
    if overload == "getitem":
        target = operator.getitem
    else:
        packet, variant = overload.split(".")
        target = getattr(getattr(torch.ops.aten, packet), variant)
    return Call(target, args, kwargs)


def match(pattern, output):
    """Unify backward from the return edge. Shared expressions must share a producer."""
    captures, matched = {}, {}

    def visit(expected, value, path):
        def fail(message):
            raise ValueError(f"{path}: {message}")

        if isinstance(expected, Var):
            if expected.role in captures and captures[expected.role] != value:
                fail(f"inconsistent producer or value for {expected.role}")
            captures[expected.role] = value
        elif isinstance(expected, Call):
            if not isinstance(value, Node) or value.op != "call_function" or value.target != expected.target:
                actual = value.target if isinstance(value, Node) else repr(value)
                fail(f"expected {expected.target}, got {actual}")
            if expected in matched:
                if matched[expected] is not value:
                    fail(f"expected shared producer {expected.target}")
                return
            matched[expected] = value
            visit(expected.args, value.args, str(expected.target))
            visit(expected.kwargs, value.kwargs, str(expected.target))
        elif isinstance(expected, (tuple, list)):
            if not isinstance(value, (tuple, list)) or len(expected) != len(value):
                fail("operand count or dimension list mismatch")
            for i, (left, right) in enumerate(zip(expected, value)):
                visit(left, right, f"{path}[{i}]")
        elif isinstance(expected, dict):
            if set(expected) != set(value):
                fail(f"unexpected keyword arguments {value}")
            for key in expected:
                visit(expected[key], value[key], f"{path}.{key}")
        elif type(expected) != type(value) or expected != value:
            fail(f"expected {expected!r}, got {value!r}")

    visit(pattern, output, "return")
    return captures, matched
