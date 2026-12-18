#!/usr/bin/env python3
"""Generate a seq32 dense decoder Kernel graph, optionally with QKV bias."""

from __future__ import annotations

import argparse
from pathlib import Path

from kernel_ir import decoder


def generate(source: Path, **options) -> str:
    if "ftlpu.kernel." not in source.read_text(encoding="utf-8"):
        raise ValueError("expected an FTLPU Kernel decoder template")
    return decoder(**options)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument(
        "--source",
        type=Path,
        default=(
            here.parent / "examples" / "qwen2_5_1_5b_decoder_layer"
            / "decoder_layer_seq32.kernel.mlir"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--intermediate-size", type=int, required=True)
    parser.add_argument("--query-heads", type=int, required=True)
    parser.add_argument("--kv-heads", type=int, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--rms-norm-eps", type=float, default=1.0e-5)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--rotary-dim", type=int)
    parser.add_argument("--rope-attention-factor", type=float, default=1.0)
    args = parser.parse_args()
    text = generate(
        args.source,
        name=args.name,
        hidden=args.hidden_size,
        intermediate=args.intermediate_size,
        query_heads=args.query_heads,
        kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        rope_theta=args.rope_theta,
        rms_norm_eps=args.rms_norm_eps,
        residual_scale=args.residual_scale,
        rotary_dim=args.rotary_dim,
        rope_attention_factor=args.rope_attention_factor,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
