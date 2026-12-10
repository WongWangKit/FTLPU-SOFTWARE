"""Import the static ONNX operators used by the stride-4 generator into StableHLO."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def translate(path):
    model = onnx.shape_inference.infer_shapes(onnx.load(path), strict_mode=True)
    graph = model.graph
    shapes = {
        v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
        for v in [*graph.input, *graph.value_info, *graph.output]
    }
    values, constants, body = {}, {}, []

    def typ(shape):
        return "tensor<" + "".join(f"{d}x" for d in shape) + "f32>"

    def emit(text, shape):
        name = f"%v{len(body)}"
        body.append(f"    {name} = {text}")
        return name, tuple(shape)

    def constant(a):
        if a.dtype != np.float32:
            raise ValueError(f"unsupported runtime constant {a.dtype}")
        if np.all(a == a.flat[0]):
            data = f"{float(a.flat[0]):.9e}"
        else:
            data = '"0x' + a.astype("<f4", copy=False).tobytes().hex() + '"'
        return emit(f"stablehlo.constant dense<{data}> : {typ(a.shape)}", a.shape)

    def get(key):
        if key not in values:
            values[key] = constant(constants[key])
        return values[key]

    def reshape(x, shape):
        if x[1] == tuple(shape):
            return x
        return emit(f"stablehlo.reshape {x[0]} : ({typ(x[1])}) -> {typ(shape)}", shape)

    def broadcast(x, shape, dims):
        if x[1] == shape:
            return x
        return emit(
            f"stablehlo.broadcast_in_dim {x[0]}, dims = {list(dims)} : "
            f"({typ(x[1])}) -> {typ(shape)}",
            shape,
        )

    def binary(op, x, y):
        assert x[1] == y[1]
        return emit(f"stablehlo.{op} {x[0]}, {y[0]} : {typ(x[1])}", x[1])

    def inferred(name):
        shape = shapes[name]
        if any(i <= 0 for i in shape):
            raise ValueError(f"expected static positive dimensions for {name}: {shape}")
        return shape

    arguments = []
    for i, arg in enumerate(graph.input):
        shape = inferred(arg.name)
        values[arg.name] = (f"%arg{i}", shape)
        arguments.append(f"%arg{i}: {typ(shape)}")
    constants.update((t.name, numpy_helper.to_array(t)) for t in graph.initializer)
    for n in graph.node:
        (key,) = n.output
        op = n.op_type
        a = {i.name: helper.get_attribute_value(i) for i in n.attribute}
        if op == "Constant":
            constants[key] = numpy_helper.to_array(a["value"])
            continue
        if op == "Identity" and n.input[0] in constants:
            constants[key] = constants[n.input[0]]
            continue
        x = get(n.input[0])
        shape = x[1]
        if op == "Conv":
            w, bias = map(get, n.input[1:])
            if a.get("group", 1) != 1 or a.get("dilations", [1, 1]) != [1, 1]:
                raise ValueError("expected ungrouped, undilated 2D convolution")
            p = a.get("pads", [0] * 4)
            s = a.get("strides", [1, 1])
            shape = (
                x[1][0],
                w[1][0],
                *(
                    (x[1][i + 2] + p[i] + p[i + 2] - w[1][i + 2]) // s[i] + 1
                    for i in range(2)
                ),
            )
            y = emit(
                f"stablehlo.convolution({x[0]}, {w[0]}) "
                f"dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], "
                f"window = {{stride = {s}, pad = [[{p[0]}, {p[2]}], [{p[1]}, {p[3]}]]}} "
                f"{{batch_group_count = 1 : i64, feature_group_count = 1 : i64}} : "
                f"({typ(x[1])}, {typ(w[1])}) -> {typ(shape)}",
                shape,
            )
            result = binary("add", y, broadcast(bias, shape, [1]))
        elif op in ("Add", "Mul"):
            operands = [get(k) for k in n.input]
            shape = np.broadcast_shapes(*(v[1] for v in operands))
            x, y = [
                broadcast(v, shape, range(len(shape) - len(v[1]), len(shape)))
                for v in operands
            ]
            result = binary("add" if op == "Add" else "multiply", x, y)
        elif op in ("Relu", "LeakyRelu"):
            alpha = float(a.get("alpha", 0.01)) if op == "LeakyRelu" else 0.0
            if not 0 <= alpha <= 1:
                raise ValueError("unsupported leaky ReLU slope")
            y = broadcast(constant(np.asarray(alpha, dtype="f4")), shape, [])
            result = binary("maximum", x, binary("multiply", x, y) if alpha else y)
        elif op == "DepthToSpace" and a["mode"] == b"CRD":
            r = a["blocksize"]
            b, c, h, w = x[1]
            shape = (b, c // (r * r), h * r, w * r)
            temp = reshape(x, (b, c // (r * r), r, r, h, w))
            perm = [0, 1, 4, 2, 5, 3]
            ps = tuple(temp[1][i] for i in perm)
            temp = emit(
                f"stablehlo.transpose {temp[0]}, dims = {perm} : "
                f"({typ(temp[1])}) -> {typ(ps)}",
                ps,
            )
            result = reshape(temp, shape)
        elif op == "Concat":
            tensors = [get(k) for k in n.input]
            dims = list(shape)
            dims[a["axis"]] = sum(t[1][a["axis"]] for t in tensors)
            shape = tuple(dims)
            result = emit(
                "stablehlo.concatenate "
                + ", ".join(t[0] for t in tensors)
                + f", dim = {a['axis']} : ("
                + ", ".join(typ(t[1]) for t in tensors)
                + f") -> {typ(shape)}",
                shape,
            )
        elif op in ("Reshape", "Unsqueeze", "Gather", "Identity"):
            if op == "Reshape":
                dims = [
                    int(v) if v else x[1][i]
                    for i, v in enumerate(constants[n.input[1]])
                ]
                if -1 in dims:
                    dims[dims.index(-1)] = int(-np.prod(shape) // np.prod(dims))
                shape = tuple(dims)
            elif op == "Unsqueeze":
                dims = list(shape)
                for axis in sorted(constants[n.input[1]]):
                    dims.insert(axis, 1)
                shape = tuple(dims)
            if op == "Gather" and (
                x[1][a["axis"]] != 1 or constants[n.input[1]].item() != 0
            ):
                raise ValueError("only singleton-axis gather is a reshape")
            if op == "Gather":
                shape = tuple(d for i, d in enumerate(shape) if i != a["axis"])
            result = reshape(x, shape)
        else:
            raise ValueError(f"unsupported ONNX operator {op}")
        values[key] = result
    (out,) = graph.output
    value, shape = get(out.name)
    return "\n".join(
        [
            "module {",
            f"  func.func @main({', '.join(arguments)}) -> {typ(shape)} {{",
            *body,
            f"    return {value} : {typ(shape)}",
            "  }",
            "}",
            "",
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("mlir", type=Path)
    args = parser.parse_args()
    args.mlir.write_text(translate(args.onnx))
