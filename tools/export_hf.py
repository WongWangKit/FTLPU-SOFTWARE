#!/usr/bin/env python3
"""Export a configured Hugging Face tensor entry to a validated torch.export bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compiler" / "tools"))
from ftlpu_frontend import export_model  # noqa: E402
from ftlpu_frontend.bundle import validate_bundle  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    mode.add_argument("--validate-bundle", type=Path, help="validate an existing bundle without loading HF")
    parser.add_argument("--verify-numerics", action="store_true")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--backend-tool", type=Path)
    parser.add_argument("--backend-pipeline", default="ftlpu-verify-kernel",
                        help="Use ftlpu-row-program with ftlpu_opt and its sibling ftlpu-compile.")
    target = parser.add_argument_group("explicit backend settings")
    target.add_argument("--target-config", type=Path)
    target.add_argument("--sxm-architecture")
    target.add_argument("--icu-compression")
    target.add_argument("--mxm-execution")
    target.add_argument("--row-tile-trials", type=int)
    target.add_argument("--row-storage-bytes", type=int)
    target.add_argument("--row-bandwidth-mbps", type=int)
    target.add_argument("--row-ingress-mbps", type=int)
    target.add_argument("--row-egress-mbps", type=int)
    parser.add_argument("--attention-precision", choices=["bf16_qkp"])
    mode.add_argument("--input-pt2", type=Path, help="trusted torch.export archive")
    parser.add_argument("--capture-only", action="store_true", help="save an HF capture without Kernel import")
    args = parser.parse_args()
    settings = {k: v for k, v in vars(args).items() if v is not None
                and k in ("target_config", "sxm_architecture", "icu_compression", "mxm_execution",
                          "row_tile_trials", "row_storage_bytes", "row_bandwidth_mbps", "row_ingress_mbps", "row_egress_mbps")}
    if args.validate_bundle is not None:
        if settings:
            parser.error("bundle validation cannot apply backend settings")
        if args.output is not None:
            parser.error("--output is only valid with --config")
        validate_bundle(args.validate_bundle)
        print(f"Bundle validation passed: {args.validate_bundle.resolve()}")
        return
    if args.output is None:
        parser.error("--config and --output are required for export")
    if args.input_pt2:
        if args.verify_numerics or args.capture_only:
            parser.error("--input-pt2 requires Kernel conversion and has no original model to compare")
        source = args.input_pt2
    else:
        try:
            source = json.loads(args.config.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, ValueError) as error:
            parser.error(f"cannot read JSON configuration {args.config}: {error}")
        if not isinstance(source, dict):
            parser.error("configuration must be a JSON object")
    export_model(source, args.output, capture_only=args.capture_only, verify_numerics=args.verify_numerics,
                 rtol=args.rtol, atol=args.atol, backend_tool=args.backend_tool,
                 backend_pipeline=args.backend_pipeline, backend_options=settings,
                 attention_precision=args.attention_precision)


if __name__ == "__main__":
    main()
