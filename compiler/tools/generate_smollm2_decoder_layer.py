#!/usr/bin/env python3
"""Compose SmolLM2 Kernel IR stages and apply imported per-matrix scales."""
import argparse
import json
import re
from pathlib import Path


def inline(path, prefix, operands, scales):
    source = path.read_text(encoding="utf-8")
    args = re.findall(r"(%\w+): tensor<([^>]+)>", source.split("->", 1)[0])
    if len(args) != len(operands):
        raise ValueError(f"unexpected input signature in {path}")
    names = {arg: value for (arg, _), value in zip(args, operands)}
    lines = []
    for line in source.splitlines():
        if line.strip().startswith("return "):
            return lines, names[line.split()[1]], [shape for _, shape in args]
        if not line.strip().startswith("%"):
            continue
        result = line.strip().split()[0]
        names[result] = f"%{prefix}_{result[1:]}"
        if "ftlpu.kernel.matmul" in line and scales is not None:
            line = re.sub(r"rhs_scale = [^ ]+", f"rhs_scale = {next(scales):.9e}", line)
        lines.append(re.sub(r"%\w+", lambda m: names[m[0]], line))
    raise ValueError(f"missing Kernel return in {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rmsnorm", type=Path, required=True)
    parser.add_argument("--attention", type=Path, required=True)
    parser.add_argument("--ffn", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--weight-scales",
        type=Path,
        help="JSON metadata emitted by import_hf_decoder_layer.py",
    )
    args = parser.parse_args()

    scales = None
    if args.weight_scales:
        values = json.loads(args.weight_scales.read_text(encoding="utf-8"))["scales"]
        scales = iter(values[key] for key in ("query", "key", "value", "output", "gate", "up", "down"))
    a, n, shapes = inline(args.rmsnorm, "norm", ["%arg0", "%arg1"], None)
    b, projected, attn = inline(args.attention, "attn", [n, "%arg2", "%arg3", "%arg4", "%arg5"], scales)
    c, y, _ = inline(args.rmsnorm, "post", ["%residual", "%arg6"], None)
    d, down, ffn = inline(args.ffn, "ffn", [y, "%arg7", "%arg8", "%arg9"], scales)
    if shapes[0] != attn[0] or shapes[0] != ffn[0]:
        raise ValueError("decoder stage input shapes differ")
    params = shapes + attn[1:] + shapes[1:] + ffn[1:]
    signature = ", ".join(f"%arg{i}: tensor<{shape}>" for i, shape in enumerate(params))
    typ = f"tensor<{shapes[0]}>"
    add = f'{{kind = "add"}} : ({typ}, {typ}) -> {typ}'
    rows = shapes[0].split("x")[0]
    output = "\n".join(["module {", f"  func.func @smollm2_135m_decoder_layer_seq{rows}({signature}) -> {typ} {{",
        *a, *b, f"    %residual = ftlpu.kernel.elementwise %arg0, {projected} {add}", *c, *d,
        f"    %out = ftlpu.kernel.elementwise %residual, {down} {add}", f"    return %out : {typ}", "  }", "}", ""])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
