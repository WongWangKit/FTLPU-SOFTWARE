"""Logical mapping and saved archive corruption tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ftlpu_frontend.bundle import create_manifest, seal_bundle, validate_bundle, write_json
from ftlpu_frontend.config import effective_config


@pytest.fixture
def capture_bundle(tmp_path):
    inputs = [
        {"name": "x", "shape": [1, 2], "dtype": "float32", "fill": 0},
        {"name": "mask", "shape": [1, 2], "dtype": "float32", "fill": 1},
    ]
    config = effective_config({"entry": "example:factory", "inputs": inputs})
    capture = {
        "inputs": [
            {"kind": "PARAMETER", "name": "p_weight", "target": "model.weight",
             "shape": [2, 3], "dtype": "float32", "hf_names": ["weight", "tied_weight"]},
            {"kind": "PARAMETER", "name": "p_bias", "target": "model.bias",
             "shape": [3], "dtype": "float32"},
            {"kind": "BUFFER", "name": "b_unused", "target": "model.unused",
             "shape": [1], "dtype": "float32"},
            {"kind": "USER_INPUT", "name": "x", "target": None, "shape": [1, 2], "dtype": "float32"},
            {"kind": "USER_INPUT", "name": "mask", "target": None, "shape": [1, 2], "dtype": "float32"},
        ],
        "outputs": [{"kind": "USER_OUTPUT", "name": "add", "shape": [1, 3], "dtype": "float32"}],
    }
    (tmp_path / "capture.pt2").write_bytes(b"archive fixture")
    (tmp_path / "capture_graph.txt").write_text("graph")
    write_json(tmp_path / "capture_signature.json", capture)
    write_json(tmp_path / "configuration.json", config)
    create_manifest(tmp_path, config, capture, {}, {}, {}, version=2)
    return tmp_path


def test_mapping_uses_signature_locations(capture_bundle):
    manifest = validate_bundle(capture_bundle)
    assert [t["position"] for t in manifest["tensors"]] == [0, 1, 2]
    assert [x["name"] for x in manifest["functions"][0]["arguments"]] == ["x", "mask"]
    assert manifest["functions"][0]["outputs"][0]["shape"] == [1, 3]


@pytest.mark.parametrize("corruption", [
    "missing", "content", "empty", "shape", "dtype", "output", "location", "duplicate",
    "manifest", "constant", "extra", "unsupported_kind", "mutation"])
def test_corrupt_bundle_rejected(capture_bundle, corruption):
    root = capture_bundle
    archive = root / "capture.pt2"
    path = root / "capture_signature.json"
    capture = json.loads(path.read_text())
    args = capture["inputs"]
    if corruption == "missing":
        archive.unlink()
    elif corruption in ("content", "empty"):
        archive.write_bytes(b"changed" if corruption == "content" else b"")
    elif corruption == "manifest":
        path = root / "manifest.json"
        capture = json.loads(path.read_text())
        capture["tensors"][0]["position"] = 99
    elif corruption == "shape":
        args[-1]["shape"] = [2, 1]
    elif corruption == "dtype":
        args[-1]["dtype"] = "float16"
    elif corruption == "output":
        capture["outputs"][0]["shape"] = [1, 4]
    elif corruption == "location":
        args[0]["target"] = None
    elif corruption == "duplicate":
        args[0]["name"] = args[1]["name"]
    elif corruption == "constant":
        args[0]["kind"] = "CONSTANT_TENSOR"
    elif corruption == "extra":
        args.append(dict(args[0], name="extra"))
    elif corruption == "unsupported_kind":
        args[0]["kind"] = "UNKNOWN"
    elif corruption == "mutation":
        capture["outputs"][0]["kind"] = "BUFFER_MUTATION"
    write_json(path, capture)
    with pytest.raises(ValueError):
        validate_bundle(root)


def test_seal_detects_reference_value_change(capture_bundle):
    root = capture_bundle
    (root / "validation").mkdir()
    np.save(root / "validation" / "reference_0.npy", np.zeros([1, 3], dtype=np.float32))
    write_json(root / "report.json", {"numerical_verification": {
        "status": "passed", "reference_outputs": [{"file": "validation/reference_0.npy"}],
    }})
    seal_bundle(root)
    validate_bundle(root)
    (root / "validation/reference_0.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        validate_bundle(root)


def test_unverified_bundle_cannot_be_sealed(capture_bundle):
    write_json(capture_bundle / "report.json", {"numerical_verification": {"status": "not_requested"}})
    with pytest.raises(ValueError, match="without serialized numerical verification"):
        seal_bundle(capture_bundle)
    assert not (capture_bundle / "bundle_checksums.json").exists()
