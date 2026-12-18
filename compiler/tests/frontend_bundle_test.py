"""Logical mapping and saved archive corruption tests."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ftlpu_frontend.bundle import create_manifest, ir_signature, seal_bundle, validate_bundle, write_json
from ftlpu_frontend.config import effective_config


@pytest.fixture
def native_bundle(tmp_path):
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
    create_manifest(tmp_path, config, capture, {}, {}, {})
    return tmp_path


def test_mapping_uses_signature_locations(native_bundle):
    manifest = validate_bundle(native_bundle)
    assert [t["position"] for t in manifest["tensors"]] == [0, 1, 2]
    assert [x["name"] for x in manifest["functions"][0]["arguments"]] == ["x", "mask"]
    assert manifest["functions"][0]["outputs"][0]["shape"] == [1, 3]


@pytest.mark.parametrize("corruption", [
    "missing", "content", "empty", "shape", "dtype", "output", "location", "duplicate",
    "manifest", "constant", "extra", "unsupported_kind", "mutation"])
def test_corrupt_bundle_rejected(native_bundle, corruption):
    root = native_bundle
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


def test_ir_scalar_multiple_results_and_dynamic_rejection():
    signature = ir_signature("func.func @main(%x: tensor<bf16>) -> (tensor<2xi64>, tensor<f32>) {}")
    assert signature["inputs"] == [{"shape": [], "dtype": "bfloat16"}]
    assert [item["dtype"] for item in signature["outputs"]] == ["int64", "float32"]
    with pytest.raises(ValueError, match="unsupported IR"):
        ir_signature("func.func @main(%x: tensor<?xf32>) -> tensor<?xf32> {}")


@pytest.mark.parametrize("config", [
    {"quantization": "w8a16"}, {"load_options": {"load_in_8bit": True}},
    {"load_options": {"quantization_config": {}}}, {"load_options": {"torch_dtype": "float32"}},
    {"inputs": [{"name": "x", "shape": [0], "dtype": "float32", "fill": 0}]},
    {"export_dtype": "float16"},
])
def test_unsupported_configuration_rejected(config):
    with pytest.raises(ValueError):
        effective_config(config)


def test_legacy_defaults_and_config_only_model_change():
    config = effective_config({})
    assert config["load_dtype"] == "float32" and config["strict"] is False
    assert config["load_options"]["attn_implementation"] == "eager"
    other = effective_config({"model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"})
    expected = copy.deepcopy(config)
    expected["model"] = other["model"]
    assert other == expected


def test_stage_errors_and_existing_work_preserved(tmp_path):
    from ftlpu_frontend.pipeline import export_model
    with pytest.raises(ValueError, match="quantized export"):
        export_model({"quantization": "w8a16"}, tmp_path)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "failed" and report["failed_stage"] == "configuration"
    assert "ValueError" in (tmp_path / "error.txt").read_text()
    before = (tmp_path / "report.json").read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        export_model({}, tmp_path)
    assert (tmp_path / "report.json").read_bytes() == before


def test_seal_detects_parameter_value_change(native_bundle):
    root = native_bundle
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


def test_unverified_bundle_cannot_be_sealed(native_bundle):
    write_json(native_bundle / "report.json", {"numerical_verification": {"status": "not_requested"}})
    with pytest.raises(ValueError, match="without serialized numerical verification"):
        seal_bundle(native_bundle)
    assert not (native_bundle / "bundle_checksums.json").exists()
