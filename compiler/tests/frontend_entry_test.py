"""JSON CLI failures and a real offline checkpoint-to-torch.export export."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
CLI = REPO / "tools" / "export_hf.py"
sys.path.insert(0, str(REPO / "compiler" / "tools"))
from ftlpu_frontend.config import effective_config


@pytest.mark.parametrize("config, message", [
    ([], "JSON object"),
    (None, "JSON object"),
    ({"load_options": None}, "load_options"),
    ({"load_options": []}, "load_options"),
    ({"schema_version": True}, "schema_version"),
    ({"loader": None}, "AutoModel"),
    ({"revision": 12}, "revision"),
    ({"exporter": None}, "exporter"),
    ({"inputs": [None]}, "each input"),
    ({"entry": "example:factory", "inputs": [
        {"name": "x", "shape": [1], "dtype": "float32", "fill": float("nan")}
    ]}, "finite"),
])
def test_malformed_configuration_is_rejected(config, message):
    with pytest.raises(ValueError, match=message):
        effective_config(config)


def run_cli(*arguments):
    return subprocess.run([sys.executable, "-B", str(CLI), *map(str, arguments)],
                          cwd=REPO, capture_output=True, text=True, timeout=180)


@pytest.mark.parametrize("script", ["export_hf.py"])
def test_help_does_not_import_optional_export_dependencies(script):
    # Even on an PyTorch host, prove help does not import torch/Transformers.
    code = """
import runpy, sys
sys.modules['torch'] = None
sys.modules['transformers'] = None
sys.argv = [sys.argv[1], '--help']
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-B", "-c", code, str(REPO / "tools" / script)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_cli_reports_bad_json_and_conflicting_modes(tmp_path):
    config = tmp_path / "bad.json"
    config.write_text("{", encoding="utf-8")
    result = run_cli("--config", config, "--output", tmp_path / "bundle")
    assert result.returncode == 2 and "cannot read JSON configuration" in result.stderr
    assert not (tmp_path / "bundle").exists()
    result = run_cli("--config", config, "--validate-bundle", tmp_path)
    assert result.returncode == 2 and "not allowed" in result.stderr


def test_cli_accepts_utf8_bom_and_records_configuration_failure(tmp_path):
    config = tmp_path / "bom.json"
    config.write_text(json.dumps({"load_options": None}), encoding="utf-8-sig")
    bundle = tmp_path / "bundle"
    result = run_cli("--config", config, "--output", bundle)
    assert result.returncode != 0 and "load_options must be an object" in result.stderr
    report = json.loads((bundle / "report.json").read_text())
    assert report["failed_stage"] == "configuration"
    assert [item["stage"] for item in report["stages"]] == ["configuration"]
    assert not (bundle / "manifest.json").exists()


def test_archive_cli_exports_local_checkpoint_from_json(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    checkpoint = tmp_path / "local checkpoint"
    torch.manual_seed(7)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2))
    model.save_pretrained(checkpoint, safe_serialization=True)
    config = tmp_path / "export.json"
    config.write_text(json.dumps({
        "model": str(checkpoint), "load_options": {"local_files_only": True},
        "inputs": [
            {"name": "input_ids", "shape": [1, 4], "dtype": "int64", "fill": 1},
            {"name": "attention_mask", "shape": [1, 4], "dtype": "int64", "fill": 1},
        ],
    }), encoding="utf-8-sig")
    bundle = tmp_path / "archive bundle"
    # The caller supplies a CPU-capable PyTorch environment; remain offline.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    result = run_cli("--config", config, "--output", bundle, "--verify-numerics", "--capture-only")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (bundle / "capture.pt2").is_file()
    report = json.loads((bundle / "report.json").read_text())
    assert report["status"] == "passed" and report["numerical_verification"]["status"] == "passed"
    assert (bundle / "bundle_checksums.json").is_file()
    assert run_cli("--validate-bundle", bundle).returncode == 0

    result = run_cli("--config", config, "--output", bundle)
    assert result.returncode != 0 and "overwrite non-empty" in result.stderr


def test_fx_metadata_guards_are_checked(tmp_path):
    torch = pytest.importorskip("torch")
    from ftlpu_frontend import import_exported_program
    from ftlpu_frontend.importer import check_coverage
    from ftlpu_frontend.patterns.matcher import checked_metadata_assert

    layer = torch.nn.Linear(32, 32, dtype=torch.bfloat16)
    x = torch.ones(1, 32, dtype=torch.bfloat16)
    ep = torch.export.export(layer, (x,))
    result = next(n for n in ep.graph.nodes if n.op == "output")
    value, = result.args[0]
    with ep.graph.inserting_before(result):
        guard = ep.graph.call_function(torch.ops.aten._assert_tensor_metadata.default,
                                       (value,), {"dtype": torch.bfloat16})
    assert checked_metadata_assert(guard)
    assert import_exported_program(ep).write(tmp_path / "good").is_file()
    guard.kwargs = {"dtype": torch.float32}
    with pytest.raises(ValueError, match="unverified tensor metadata"):
        import_exported_program(ep).write(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError, match="unverified tensor metadata"):
        check_coverage(ep, set(ep.graph.nodes) - {guard})


def test_linear_kernel_and_reference_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    from ftlpu_frontend.bundle import ir_signature
    from ftlpu_frontend import export_model
    from ftlpu_frontend.capture import load_saved_program

    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.SiLU()).eval()
    x = torch.randn(2, 32)
    manifest = export_model(model, tmp_path, example_inputs=(x,))
    source = (tmp_path / "model.kernel.mlir").read_text(encoding="utf-8")
    assert ir_signature(source)["name"] == "forward"
    for op in ("transpose", "matmul", "bias_add", "swish"):
        assert f"ftlpu.kernel.{op}" in source
    torch.testing.assert_close(load_saved_program(tmp_path, manifest)(x), model(x))


def test_batched_gated_projection_and_archive_only(tmp_path):
    torch = pytest.importorskip("torch")
    from ftlpu_frontend import export_model
    from ftlpu_frontend.capture import load_saved_program

    class Gate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(8, 16)
            self.up = torch.nn.Linear(8, 16, bias=False)

        def forward(self, x):
            return torch.nn.functional.silu(self.gate(x)) * self.up(x)

    x = torch.randn(2, 3, 8)
    for name, model in [("gate", Gate()), ("unsupported", torch.nn.Sequential(Gate(), torch.nn.Tanh()))]:
        root = tmp_path / name
        root.mkdir()
        model.eval()
        if name == "unsupported":
            with pytest.raises(ValueError, match="aten.tanh"):
                export_model(model, tmp_path / "failure", example_inputs=(x,))
            assert not (tmp_path / "failure/manifest.json").exists()
        manifest = export_model(model, root, example_inputs=(x,), capture_only=name == "unsupported")
        torch.testing.assert_close(load_saved_program(root, manifest)(x), model(x))
        source = root / "model.kernel.mlir"
        assert ("kernel" in manifest) == source.exists() == (name == "gate")
        if source.exists():
            ir = source.read_text()
            assert ir.count("ftlpu.kernel.matmul") == 2
            assert ir.count("ftlpu.kernel.bias_add") == 1
            assert ir.count("ftlpu.kernel.reshape") == 4
            assert 'kind="multiply"' in ir and "tensor<2x3x16xf32>" in ir
            assert (root / "weights/arg0.bin").is_file()
