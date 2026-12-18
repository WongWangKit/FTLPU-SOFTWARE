"""Generate the Qwen3 decoder with explicit Q/K head norms."""
import argparse
from pathlib import Path
from generate_dense_decoder_layer import generate as decoder


def generate() -> str:
    return decoder(name="qwen3_0_6b_decoder_layer_seq32", hidden=1024,
                   intermediate=3072, query_heads=16, kv_heads=8, head_dim=128,
                   rope_theta=1e6, rms_norm_eps=1e-6, qk_norm=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generate(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
