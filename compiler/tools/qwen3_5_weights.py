"""Read legacy DeltaNet weights and inputs without importing a compiler fixture."""
import json
from pathlib import Path
import numpy as np
from qwen3_5_reference import Qwen35DeltaConfig, Qwen35DeltaWeights


def load_imported_layer(directory: Path):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("layer_type") != "linear_attention":
        raise ValueError("compiled DeltaNet path requires a linear_attention layer")
    c = Qwen35DeltaConfig.from_hf(metadata)
    shapes = dict(in_proj_qkv=(c.conv_width, c.hidden_size),
        in_proj_z=(c.value_width, c.hidden_size), in_proj_b=(c.num_value_heads, c.hidden_size),
        in_proj_a=(c.num_value_heads, c.hidden_size), out_proj=(c.hidden_size, c.value_width),
        gate_proj=(c.intermediate_size, c.hidden_size), up_proj=(c.intermediate_size, c.hidden_size),
        down_proj=(c.hidden_size, c.intermediate_size))
    # Import files use native Matmul [in, out] order; this harness accepts
    # Linear [out, in]. A reshape without the transpose silently scrambles
    # rectangular real checkpoint projections.
    packed = {name: np.fromfile(directory / f"{name}.i8.bin", "i1").reshape(shape[1], shape[0]).T.copy()
              for name, shape in shapes.items()}
    scales = metadata["scales"]
    values = {name: packed[name].astype(np.float32) * np.float32(scales[name]) for name in shapes}
    def read_bf16(name, shape):
        return (np.fromfile(directory / f"{name}.bf16.bin", "<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)
    values.update(conv1d=read_bf16("conv1d", (c.conv_width, c.conv_kernel_size)),
                  delta_norm=read_bf16("delta_norm", (c.value_head_dim,)),
                  input_norm=read_bf16("input_norm", (c.hidden_size,)),
                  post_attention_norm=read_bf16("post_attention_norm", (c.hidden_size,)),
                  dt_bias=np.fromfile(directory / "dt_bias.f32.bin", "<f4"),
                  a_log=np.fromfile(directory / "a_log.f32.bin", "<f4"))
    x = read_bf16("input", (metadata["seq_len"], c.hidden_size))
    return x, Qwen35DeltaWeights(**values), packed, scales, c
