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


@pytest.mark.parametrize("input_type", [torch.bfloat16, torch.float32])
def test_explicit_rounding_in_residual(input_type):
    class Residual(torch.nn.Module):
        def forward(self, x, update, gate):
            if update.dtype != torch.bfloat16:
                update = update.bfloat16()
            inc = (gate.float() * update.float()).bfloat16()
            return (x.float() + inc.float()).bfloat16()

    args = tuple(torch.ones(3, 96, dtype=d) for d in (torch.bfloat16, input_type, torch.bfloat16))
    src = import_exported_program(torch.export.export(Residual(), args)).source
    cast = int(input_type == torch.float32)
    assert src.count('kind="cast"') == cast
    assert src.count("ftlpu.vector_require_fp32") == 2 + cast
    assert src.count("-> tensor<3x96xbf16>") == 3 + cast
    assert src.index('kind="multiply"') < src.index('kind="add"')


def test_rounded_rms_with_multiple_observable_edges():
    class Scale(torch.nn.Module):
        def forward(self, x, gain, scale, shift):
            y = torch.nn.functional.rms_norm(x.float(), (96,), gain, 1e-5).bfloat16()
            y = (y.float() * scale.float()).bfloat16()
            return (y.float() + shift.float()).bfloat16()

    x = torch.ones(5, 96, dtype=torch.bfloat16)
    args = (x, torch.ones(96), x.clone(), x.clone())
    src = import_exported_program(torch.export.export(Scale(), args)).source
    assert src.count("ftlpu.kernel.rms_norm") == 1
    assert src.count('kind="multiply"') == src.count('kind="add"') == 1
    assert src.count("-> tensor<5x96xbf16>") == 4


@pytest.mark.parametrize("case", ["broadcast", "shared", "wide", "missing_round"])
def test_reject_partial_rounding_pattern(case):
    class Partial(torch.nn.Module):
        def forward(self, x, y, bias):
            value = x.float() * y.float()
            if case == "shared":
                return value, value.bfloat16()
            if case == "missing_round":
                return (value + bias.float()).bfloat16()
            return value.bfloat16()

    shape = (1, 3, 96) if case == "wide" else (3, 96)
    x = torch.ones(shape, dtype=torch.bfloat16)
    y = x[0] if case == "broadcast" else x.clone()
    ep = torch.export.export(Partial(), (x, y, x.clone()))
    with pytest.raises(ValueError, match="unsupported ATen operator"):
        import_exported_program(ep)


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


@pytest.mark.parametrize("tokens", [1, 3])
def test_recurrent_region_between_producers_and_consumers(tokens):
    from fx_gated_delta_rule_test import Recurrence

    class Block(Recurrence):
        def forward(self, state, beta, q, k, v, decay):
            y, next_state = super().forward(q, k, v, decay * .875, beta * .75, state)
            return next_state, y * .5, y

    args = (torch.randn(64, 32), torch.rand(tokens, 2),
            *(torch.randn(tokens, 64).bfloat16() for _ in range(3)), torch.rand(tokens, 2))
    kernel = import_exported_program(torch.export.export(Block(), args, strict=False), state={"state": 0})
    assert kernel.source.count("ftlpu.kernel.gated_delta_rule") == 1
    assert kernel.source.count("ftlpu.kernel.vector_alu") == 3
    assert kernel.abi["outputs"][0]["state_input"] == 0


@pytest.mark.parametrize("n,k", [(319, 321), (320, 320), (321, 319), (321, 321)])
def test_w8_grid_and_tail(tmp_path, n, k):
    from ftlpu_frontend.block_linear import BlockLinear
    model = BlockLinear.from_weight(torch.randn(n, k).bfloat16(), 320)
    x = torch.randn(2, k).bfloat16()
    ep = torch.export.export(model, (x,), strict=False)
    kernel = import_exported_program(ep)
    assert kernel.source.count("rhs_block_size=320") == 1
    row = next(r for r in kernel.abi["operands"] if r.get("block_size"))
    assert row["scale_shape"] == [(n+319)//320, (k+319)//320]
    assert kernel.builder.bindings.data[row["file"]] == model.codes.T.contiguous().numpy().tobytes()
    archive = tmp_path / "weight.pt2"
    torch.export.save(ep, archive)
    saved = import_exported_program(torch.export.load(archive))
    assert saved.source == kernel.source
    assert saved.abi["operands"] == kernel.abi["operands"]


@pytest.mark.parametrize("bad", [0., -1., float("nan"), float("inf")])
def test_invalid_block_scale(bad):
    from ftlpu_frontend.block_linear import BlockLinear
    model = BlockLinear(torch.ones(64, 32, dtype=torch.int8), torch.tensor([[1.], [bad]]), 32)
    ep = torch.export.export(model, (torch.ones(2, 32).bfloat16(),), strict=False)
    with pytest.raises(ValueError, match="block scales must be"):
        import_exported_program(ep)


@pytest.mark.parametrize("position", [0, 3])
def test_pre_moe_rounding_and_state(position):
    from deepseek_v41_pre_moe_module import PreMoE, synthetic_parameters
    model = PreMoE(synthetic_parameters(), 1e-5, position=position, groups=2, iterations=2)
    inputs = (torch.randn(4, 4, 64).bfloat16(), torch.randn(4, 4).bfloat16())
    if position:
        inputs += (torch.randn(16, 128).bfloat16(),)
    ep = torch.export.export(model, inputs, strict=False)
    kernel = import_exported_program(ep, state={"cache": 18} if position else None)
    for op, count in (("hc_mixes", 2), ("hc_pre", 2), ("hc_post", 1), ("rope", 3),
                      ("dense_attention", 1), ("block_fp8_projection", 5)):
        assert kernel.source.count("ftlpu.kernel." + op) == count
    assert "groups=2:i64" in kernel.source
    assert kernel.source.count("quantize_activation=false") == 5
    if position:
        assert "ftlpu.kernel.update_rows" in kernel.source and "state_input" in kernel.abi["outputs"][18]
    else:
        assert "sliding_window=128" in kernel.source


def test_decode_rejects_unfilled_kv_rows():
    from deepseek_v41_pre_moe_module import PreMoE, synthetic_parameters
    model = PreMoE(synthetic_parameters(), 1e-5, position=3, groups=2, iterations=2)
    with pytest.raises(ValueError, match="live KV window"):
        model(torch.randn(4, 4, 64).bfloat16(), torch.randn(4, 4).bfloat16(),
              torch.randn(20, 128).bfloat16())


def test_state_replay_checks_both_abi_directions(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    from run_fx_device import _physical_states, _states
    from model_evidence import MissingEvidence

    shape = [64, 32]
    dtype = "torch.float32"
    tensor = "tensor<64x32xf32>"
    abi = dict(operands=[dict(index=0, transform="identity", state_output=0, type=tensor,
                             sources=[dict(name="carry", shape=shape, dtype=dtype)])],
               outputs=[dict(state_input=0, kernel_type=tensor, export_shape=shape, export_dtype=dtype)])
    assert _states(abi) == {"carry": (0, 0, tensor)}
    source = dict(binding_index=1, logical_argument=0, shape=shape, dtype="f32",
                  source_offset=0, source_contiguous=True)
    graph = dict(input_sources=[source], external_output_indices=[0])
    assert _physical_states(abi, graph, 2) == {"carry": ([(1, 0, 8192)], 0, tensor)}
    assert _physical_states(abi, None, 1) == {"carry": ([(0, 0, 8192)], 0, tensor)}
    first = dict(source, shape=[32, 32])
    last = dict(first, binding_index=0, source_offset=1024)
    split = dict(graph, input_sources=[last, first])
    assert _physical_states(abi, split, 2) == {"carry": ([(1, 0, 4096), (0, 4096, 4096)], 0, tensor)}
    for field, bad in (("binding_index", 1), ("source_offset", 1023), ("source_offset", 1025),
                       ("shape", [31, 32]), ("shape", [33, 32])):
        with monkeypatch.context() as change:
            change.setitem(last, field, bad)
            with pytest.raises(MissingEvidence):
                _physical_states(abi, split, 2)
    for field, bad in (("source_offset", 1), ("source_contiguous", False), ("dtype", "bf16"),
                       ("binding_index", 2), ("shape", [32, 64])):
        with monkeypatch.context() as change:
            change.setitem(source, field, bad)
            with pytest.raises(MissingEvidence):
                _physical_states(abi, graph, 2)
    with pytest.raises(MissingEvidence):
        _physical_states(abi, dict(graph, input_sources=[source, source]), 2)
    for field, bad in (("state_input", 2), ("export_dtype", "torch.bfloat16"), ("export_shape", [32, 64])):
        with monkeypatch.context() as change:
            change.setitem(abi["outputs"][0], field, bad)
            with pytest.raises(MissingEvidence):
                _states(abi)


@pytest.mark.parametrize("tokens", [1, 32])
def test_convolution_history_and_recurrent_state(tokens):
    from fx_gated_delta_rule_test import Stateful

    args = (torch.randn(tokens, 32).bfloat16(), torch.randn(3, 32).bfloat16(),
            torch.randn(tokens, 64).bfloat16(), torch.rand(tokens, 2),
            torch.rand(tokens, 2), torch.randn(64, 32))
    model = Stateful()
    program = torch.export.export(model, args, strict=False)
    kernel = import_exported_program(program, state={"state": 1, "history": 2})
    assert kernel.source.count("ftlpu.kernel.depthwise_conv1d") == 1
    assert kernel.source.count("ftlpu.kernel.gated_delta_rule") == 1
    assert kernel.abi["outputs"][1]["state_input"] != kernel.abi["outputs"][2]["state_input"]
    with pytest.raises(ValueError, match="invalid state edge"):
        import_exported_program(program, state={"state": 2, "history": 1})


@pytest.mark.parametrize("tokens", [1, 4])
def test_gated_block_preserves_state_edges_and_fp32_gates(tokens):
    from fx_gdn_block import sample

    model, inputs = sample(tokens, hidden=64, heads=1, dim=32)
    ep = torch.export.export(model, inputs, strict=False)
    kernel = import_exported_program(ep, state={"state": 1, "history": 2})
    for op, count in (("depthwise_conv1d", 1), ("gated_delta_rule", 1),
                      ("l2_norm", 2), ("rms_norm", 1)):
        assert kernel.source.count("ftlpu.kernel." + op) == count
    for op in ("sigmoid", "softplus", "exp"):
        assert kernel.source.count(f'kind="{op}"') == 1
    y, carry, history = kernel.abi["outputs"]
    assert y["export_shape"] == [tokens, 64]
    assert carry["export_shape"] == [64, 32] and carry["export_dtype"] == "torch.float32"
    assert history["export_shape"] == [3, 128] and history["export_dtype"] == "torch.bfloat16"
    assert carry["state_input"] != history["state_input"]
