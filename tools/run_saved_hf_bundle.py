#!/usr/bin/env python3
"""Execute a verified saved PyTorch bundle; no HF loader or torch.export is needed."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compiler" / "tools"))
from ftlpu_frontend.bundle import validate_bundle, write_json  # noqa: E402


def run_saved_bundle(root: Path) -> dict:
    import numpy as np
    import torch
    from torch.utils._pytree import tree_flatten
    from ftlpu_frontend.capture import load_saved_program
    from ftlpu_frontend.tensor_io import torch_tensor

    start = time.perf_counter()
    root = Path(root)
    manifest = validate_bundle(root)
    seal = json.loads((root / "bundle_checksums.json").read_text(encoding="utf-8"))
    verification = seal["verification"]
    if verification["status"] != "passed":
        raise ValueError("saved bundle does not have successful numerical verification")
    if "validation_inputs" in manifest:
        inputs = tuple(torch_tensor(np.load(root / spec["file"], allow_pickle=False), spec["dtype"])
                       for spec in manifest["validation_inputs"])
    else:
        inputs = tuple(torch.full(spec["shape"], spec["fill"], dtype=getattr(torch, spec["dtype"]))
                       for spec in manifest["configuration"]["inputs"])
    program = load_saved_program(root, manifest)
    with torch.inference_mode():
        values, _ = tree_flatten(program(*inputs))
    references = verification["reference_outputs"]
    if len(values) != len(references):
        raise ValueError("saved output count differs from verified reference")
    errors = []
    tolerance = verification["archive"]
    for value, reference in zip(values, references):
        expected = torch_tensor(np.load(root / reference["file"], allow_pickle=False), reference["dtype"])
        actual = torch_tensor(value).cpu()
        if tolerance.get("criterion") == "legacy_bf16_checkpoint":
            from ftlpu_frontend.profile_validation import check_legacy_bf16
            check_legacy_bf16(actual.float().numpy(), expected.float().numpy())
        else:
            torch.testing.assert_close(actual, expected, rtol=tolerance["rtol"], atol=tolerance["atol"])
        errors.append(float((actual.to(torch.float64) - expected.to(torch.float64)).abs().max())
                      if actual.numel() else 0.0)
    return {"status": "passed", "bundle": str(root.resolve()),
            "mode": "saved_archive_bundle", "hf_loading": False, "torch_capture": False,
            "kernel_conversion": False, "artifact_checksums": "passed",
            "max_absolute_errors": errors, "criterion": tolerance.get("criterion", "strict_torch_close"),
            "rtol": tolerance.get("rtol"), "atol": tolerance.get("atol"),
            "elapsed_seconds": round(time.perf_counter() - start, 6)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--device-build", type=Path, help="execute compiled row calls on CModel")
    parser.add_argument("--package-build", type=Path,
                        help="use the resident package runner from a separate matching CModel build")
    parser.add_argument("--target-config", type=Path)
    parser.add_argument("--output", type=Path, help="new device evidence directory")
    parser.add_argument("--row-output-starts", help="select exact output stripe starts, e.g. 0,14720")
    parser.add_argument("--reuse-row-executions", type=Path, metavar="PREVIOUS_OUTPUT",
                        help="verify and reuse complete calls from a trusted local run, execute missing calls")
    parser.add_argument("--package-trace", choices=("off", "full"),
                        help="off for numerical outputs, full for timing, trace, ICU and checkpoint reuse")
    parser.add_argument("--sim-mxm-threads", type=int, help="host threads, bounded by the target MXM count")
    args = parser.parse_args()
    if (args.package_build or args.package_trace or args.sim_mxm_threads is not None) and not args.device_build:
        parser.error("CModel options require --device-build")
    if args.reuse_row_executions is not None and not args.device_build:
        parser.error("--reuse-row-executions requires --device-build")
    if args.row_output_starts is not None and not args.device_build:
        parser.error("--row-output-starts requires --device-build")
    device = (args.device_build, args.target_config, args.output)
    if any(device) and not all(device):
        parser.error("--device-build, --target-config and --output are required together")
    if args.report is not None and args.report.exists():
        parser.error("choose a new --report path")
    if args.device_build:
        from row_device import run_row_bundle
        result = run_row_bundle(args.bundle, *device, output_starts=args.row_output_starts,
                                previous=args.reuse_row_executions, package_trace=args.package_trace,
                                sim_mxm_threads=args.sim_mxm_threads, package_build=args.package_build)
    else:
        result = run_saved_bundle(args.bundle)
    if args.report is not None:
        if args.report.exists():
            raise ValueError(f"Refusing to overwrite existing reuse report: {args.report}")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
