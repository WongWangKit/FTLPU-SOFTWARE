"""Compose canonical SmolLM2 Kernel functions without altering model arithmetic."""
import argparse
import json
import re
from pathlib import Path


def inline(path, stem, arguments, scales=None):
    text = path.read_text(encoding="utf-8")
    body = text.splitlines()
    if not body[1].strip().startswith("func.func ") or body[1].count("%arg") != len(arguments):
        raise ValueError(f"{path}: expected canonical Kernel input signature")
    names = {f"%arg{i}": value for i, value in enumerate(arguments)}
    ops = []
    for line in body[2:]:
        if line.strip().startswith("return "):
            return ops, names[line.split()[1]]
        value = line.strip().split()[0]
        if not re.fullmatch(r"%[0-9]+", value) or "ftlpu.kernel." not in line:
            raise ValueError(f"{path}: expected a canonical Kernel operation")
        names[value] = f"%{stem}_{value[1:]}"
        if scales and "ftlpu.kernel.matmul" in line:
            weight = re.search(r", (%arg[0-9]+)\)", line)[1]
            role = names[weight][1:].removesuffix("_weight")
            line = re.sub(r"rhs_scale = [^ ]+", f"rhs_scale = {scales[role]:.9e}", line)
        ops.append(re.sub(r"%(?:arg)?[0-9]+", lambda m: names[m[0]], line))
    raise ValueError(f"{path}: missing return")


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

    scales = json.loads(args.weight_scales.read_text())["scales"] if args.weight_scales else None
    rms1, normalized = inline(args.rmsnorm, "rms1", ["%x", "%input_norm_weight"])
    attention, attn = inline(args.attention, "attention",
        [normalized, "%query_weight", "%key_weight", "%value_weight", "%output_weight"], scales)
    rms2, norm = inline(args.rmsnorm, "rms2", ["%residual1", "%post_attention_norm_weight"])
    ffn, down = inline(args.ffn, "ffn", [norm, "%gate_weight", "%up_weight", "%down_weight"], scales)
    ty = "tensor<128x576xbf16>"

    def add(result, x, y):
        return (f'    %{result} = ftlpu.kernel.elementwise {x}, {y} {{kind = "add"}} '
                f': ({ty}, {ty}) -> {ty}')

    output = f"""module {{
  func.func @smollm2_135m_decoder_layer_seq128(
      %x: tensor<128x576xbf16>, %input_norm_weight: tensor<576xbf16>,
      %query_weight: tensor<576x576xi8>, %key_weight: tensor<576x192xi8>,
      %value_weight: tensor<576x192xi8>, %output_weight: tensor<576x576xi8>,
      %post_attention_norm_weight: tensor<576xbf16>, %gate_weight: tensor<576x1536xi8>,
      %up_weight: tensor<576x1536xi8>, %down_weight: tensor<1536x576xi8>) -> {ty} {{
"""
    output += "\n".join([*rms1, *attention, add("residual1", "%x", attn), *rms2, *ffn,
                          add("result", "%residual1", down), f"    return %result : {ty}", "  }", "}", ""])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
