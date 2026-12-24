"""Cross-entry, precision and coverage checks using the C++ verifier."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler/tools"))
from ftlpu_frontend import export_model, import_exported_program
from ftlpu_frontend.bundle import validate_bundle


def test_module_program_archive_and_cli(tmp_path, monkeypatch):
    from ftlpu_frontend import hf, importer

    layer = torch.nn.Linear(32, 32, dtype=torch.bfloat16).eval()
    x = torch.ones(2, 32, dtype=torch.bfloat16)
    live = tmp_path / "live"
    # Stub only checkpoint loading. Exercise the real HF entry and capture.
    monkeypatch.setattr(hf, "load_model", lambda config: torch.nn.Sequential(layer))
    config = {"model": str(tmp_path), "entry": "ftlpu_frontend.hf:submodule_entry",
              "entry_options": {"module_path": "0"}, "load_dtype": "bfloat16",
              "strict": False, "inputs": [{"name": "input", "shape": [2, 32],
                                          "dtype": "bfloat16", "fill": 1}]}
    convert = Mock(wraps=import_exported_program)
    monkeypatch.setattr(importer, "import_exported_program", convert)
    for name, source, options in [
        ("live", layer, {"example_inputs": (x,)}),
        ("hf", config, {}),
        ("program", torch.export.export(layer, (x,)), {}),
        ("saved", live / "capture.pt2", {}),
    ]:
        convert.reset_mock()
        export_model(source, tmp_path / name, **options)
        convert.assert_called_once()
        assert isinstance(convert.call_args.args[0], torch.export.ExportedProgram)
    subprocess.run([sys.executable, "-B", str(ROOT / "tools/export_hf.py"), "--input-pt2",
                    str(live / "capture.pt2"), "--output", str(tmp_path / "cli")], check=True)
    index = validate_bundle(live)["kernel"]
    for source in ("hf", "program", "saved", "cli"):
        assert validate_bundle(tmp_path / source)["kernel"] == index
    data = json.loads((live / "bindings.json").read_text())
    assert [r["kind"] for r in data["operands"]] == ["PARAMETER", "PARAMETER", "USER_INPUT"]
    assert "file" not in data["operands"][-1]
    assert not (live / "graph.json").exists()
    assert "ftlpu.logical_inputs" not in (live / "model.kernel.mlir").read_text()


def test_missing_aten_rule_cannot_fall_back_to_another_importer(tmp_path, monkeypatch):
    from ftlpu_frontend.ops import RULES

    class Add(torch.nn.Module):
        def forward(self, x):
            return x + x

    monkeypatch.delitem(RULES, torch.ops.aten.add.Tensor)
    with pytest.raises(ValueError, match="unsupported ATen operator"):
        export_model(Add(), tmp_path, example_inputs=(torch.ones(2, 32),))
    assert not (tmp_path / "model.kernel.mlir").exists()
    assert not (tmp_path / "manifest.json").exists()


def test_program_binding_respects_nested_args_and_kwargs(tmp_path):
    from ftlpu_frontend.bundle import capture_signature
    from ftlpu_frontend.pipeline import _backend_inputs

    class Mix(torch.nn.Module):
        def forward(self, pair, *, offset):
            return pair[0] * pair[1] + offset

    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    program = torch.export.export(Mix(), ((x, x + 1),), {"offset": x + 2})
    path = tmp_path / "nested.pt2"
    torch.export.save(program, path)
    replay = torch.export.load(path)
    signature = capture_signature(replay)
    bindings = _backend_inputs(replay, signature, None)
    assert list(bindings) == [s["name"] for s in signature["inputs"]]
    assert all(torch.equal(value, x + i) for i, value in enumerate(bindings.values()))
    signature["inputs"][-1]["shape"] = [4, 3]
    with pytest.raises(ValueError, match="shape/dtype mismatch"):
        _backend_inputs(replay, signature, None)


def test_linear_rounds_once_and_separate_add_keeps_rounding():
    class Separate(torch.nn.Module):
        def forward(self, x, w, bias):
            return x @ w + bias

    x = torch.ones(2, 32, dtype=torch.bfloat16)
    layer = torch.nn.Linear(32, 32, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, 0] = 1
        layer.weight[:, 1] = 1 / 256
        layer.bias.fill_(-1)
    args = (x, layer.weight.T.detach(), layer.bias.detach())
    separate = Separate()
    assert (separate(*args) == 0).all()
    assert (layer(x) == 1 / 256).all()
    for mod, inputs, dtype in [(layer, (x,), "f32"), (separate, args, "bf16")]:
        ir = import_exported_program(torch.export.export(mod, inputs)).source
        mm, = [line for line in ir.splitlines() if "kernel.matmul" in line]
        add, = [line for line in ir.splitlines() if "kernel.bias_add" in line]
        assert mm.endswith("-> tensor<2x32x" + dtype + ">")
        assert f"(tensor<2x32x{dtype}>, tensor<32xbf16>) -> tensor<2x32xbf16>" in add


def test_local_norm_and_plain_aten_share_a_graph():
    class Norm(torch.nn.Module):
        def __init__(self, direct):
            super().__init__()
            self.direct = direct
            self.gamma = torch.nn.Parameter(torch.ones(32))

        def forward(self, x):
            y = x + x
            if self.direct:
                out = torch.nn.functional.rms_norm(y, (32,), self.gamma, 1e-5)
            else:
                out = (y * torch.rsqrt((y ** 2).mean(-1, keepdim=True) + 1e-5)) * self.gamma
            return torch.nn.functional.silu(out) + x

    args = (torch.randn(4, 32),)
    direct, expanded = [import_exported_program(torch.export.export(Norm(d), args)) for d in (True, False)]
    assert direct.source == expanded.source
    assert expanded.source.count("kernel.rms_norm") == 1
    assert expanded.abi["patterns"][0]["kind"] == "rms_norm"


def test_shared_intermediate_and_state_outputs(tmp_path):
    class Step(torch.nn.Module):
        def forward(self, x, history):
            activated = torch.nn.functional.silu(x)
            return activated * history, activated
    x = torch.randn(2, 32)
    ep = torch.export.export(Step(), (x, x.clone()))
    kernel = import_exported_program(ep, state={"history": 1})
    assert not kernel.abi["patterns"]
    assert kernel.source.count("kernel.swish") == 1
    assert kernel.abi["outputs"][1]["state_input"] == 1
    assert kernel.abi["operands"][1]["state_output"] == 1
    with pytest.raises(ValueError, match="invalid state"):
        import_exported_program(ep, state={"missing": 1})
    kernel.write(tmp_path)
    with pytest.raises(ValueError, match="shape/dtype"):
        kernel.bind(tmp_path, dict(x=x, history=x.double()))


def test_unsupported_alpha_and_mutation():
    class Scale(torch.nn.Module):
        def forward(self, x):
            return torch.add(x, x, alpha=2)

    class Mutate(torch.nn.Module):
        def forward(self, x):
            return x.add_(x)

    for model, error in ((Scale(), "alpha"), (Mutate(), "mutation|MUTATION")):
        with pytest.raises(ValueError, match=error):
            import_exported_program(torch.export.export(model, (torch.ones(2, 32),)))


def test_verification_is_required(tmp_path, monkeypatch):
    monkeypatch.delenv("FTLPU_OPT", raising=False)
    monkeypatch.setattr(shutil, "which", lambda tool: None)
    ep = torch.export.export(torch.nn.SiLU(), (torch.ones(2, 32),))
    with pytest.raises(ValueError, match="ftlpu_opt"):
        export_model(ep, tmp_path)
    assert not (tmp_path / "manifest.json").exists()
    assert not (tmp_path / "model.kernel.mlir").exists()


def test_unknown_kernel_rejected_by_cpp():
    from ftlpu_frontend.kernel import verify_kernel
    source = """module {
      func.func @bad(%v: tensor<1x32xf32>) -> tensor<1x32xf32> {
        %r = "ftlpu.kernel.invalid_op"(%v) : (tensor<1x32xf32>) -> tensor<1x32xf32>
        return %r : tensor<1x32xf32>
      }
    }"""
    with pytest.raises(ValueError, match="Kernel verification failed"):
        verify_kernel(source)


def test_batched_bf16_linear_preserves_leading_dimensions():
    layer = torch.nn.Linear(64, 32, dtype=torch.bfloat16)
    x = torch.ones(2, 3, 4, 64, dtype=torch.bfloat16)
    kernel = import_exported_program(torch.export.export(layer, (x,)))
    assert kernel.source.count("kernel.reshape") == 2
    assert "-> tensor<24x32xf32>" in kernel.source
    assert "-> tensor<24x32xbf16>" in kernel.source
    assert kernel.abi["outputs"][0]["kernel_type"] == "tensor<2x3x4x32xbf16>"


def test_reject_disconnected_computation():
    ep = torch.export.export(torch.nn.SiLU(), (torch.ones(2, 32),))
    x = next(n for n in ep.graph.nodes if n.op == "placeholder")
    output = next(n for n in ep.graph.nodes if n.op == "output")
    with ep.graph.inserting_before(output):
        extra = ep.graph.call_function(torch.ops.aten.add.Tensor, (x, x))
        extra.meta["val"] = x.meta["val"]
    with pytest.raises(ValueError, match="unconsumed operation"):
        import_exported_program(ep)


@pytest.mark.parametrize("tokens", [1, 32])
def test_delta_recurrence_state_and_precision(tokens):
    from fx_gated_delta_rule_test import Recurrence

    inputs = tuple([torch.ones(tokens, 64, dtype=torch.bfloat16) for _ in range(3)] +
                   [torch.ones(tokens, 2) for _ in range(2)] + [torch.randn(64, 32)])
    ep = torch.export.export(Recurrence(), inputs, strict=False)
    module = import_exported_program(ep, state={"state": 1})
    assert module.source.count("ftlpu.kernel.gated_delta_rule") == 1
    assert module.abi["outputs"][1]["state_input"] == 5
    with pytest.raises(ValueError, match="invalid state edge"):
        import_exported_program(ep, state={"state": 0})

    class RoundedCarry(Recurrence):
        def forward(self, *args):
            output, carry = super().forward(*args)
            return output, carry.bfloat16().float()

    with pytest.raises(ValueError, match="unsupported ATen operator"):
        import_exported_program(torch.export.export(RoundedCarry(), inputs, strict=False))
