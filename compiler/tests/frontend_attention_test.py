"""Check the rounded head, rotary and token-major attention regions across PT2 replay."""
import json
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler/tools"))
from ftlpu_frontend import export_model, import_exported_program
from ftlpu_frontend.attention import attention_bshd, head_rms_norm, multi_axis_rope
from ftlpu_frontend.bundle import validate_bundle


class Head(torch.nn.Module):
    def forward(self, x, gamma, positions, k, v):
        q = head_rms_norm(x, gamma, 1e-5).reshape(k.shape[1:])
        q = multi_axis_rope(q, positions, 16, 10000.).unsqueeze(0)
        return attention_bshd(q, k, v).reshape(k.shape[1], -1)


def inputs(width=128):
    gen = torch.Generator().manual_seed(43)
    x = torch.randn(10, width, generator=gen).bfloat16()
    gamma = torch.randn(width, generator=gen)
    positions = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    k = torch.randn(1, 5, 2, width, generator=gen).bfloat16()
    v = torch.randn(1, 5, 2, 32, generator=gen).bfloat16()
    return x, gamma, positions, k, v


def test_eager_rounding_and_unrotated_suffix():
    x, gamma, positions, k, v = inputs()
    row = head_rms_norm(x, gamma, 1e-5)
    assert row.dtype == torch.float32
    expected = torch.nn.functional.rms_norm(x.float(), (128,), gamma, 1e-5).reshape(5, 2, 128)
    angles = (positions[:, :, None] / 10000. ** (torch.arange(16) / 16)).flatten(1)
    cosine, sine = (action(angles)[:, None].bfloat16() for action in (torch.cos, torch.sin))
    low, high, tail = expected.bfloat16().split([48, 48, 32], dim=-1)
    q = torch.cat((low * cosine - high * sine, high * cosine + low * sine, tail), -1)
    assert torch.equal(multi_axis_rope(row.reshape(5, 2, 128), positions, 16, 10000.), q)
    scores = torch.einsum("thd,shd->hts", q.float(), k[0].float())
    p = (scores * (128 ** -.5)).softmax(-1)
    result = torch.einsum("hts,shd->thd", p.bfloat16().float(), v[0].float()).bfloat16()
    assert torch.equal(Head()(x, gamma, positions, k, v), result.reshape(5, 64))
    assert not torch.equal(result, torch.einsum("hts,shd->thd", p, v[0].float()).bfloat16())


@pytest.mark.parametrize("width", [96, 128])
def test_export_and_archive_with_and_without_tail(tmp_path, width):
    live, replay = tmp_path / "live", tmp_path / "replay"
    export_model(Head(), live, example_inputs=inputs(width), attention_precision="bf16_qkp",
                 verify_numerics=True, rtol=0, atol=0)
    export_model(live / "capture.pt2", replay, attention_precision="bf16_qkp")
    assert validate_bundle(live)["kernel"] == validate_bundle(replay)["kernel"]
    abi = json.loads((live / "bindings.json").read_bytes())
    assert [p["kind"] for p in abi["patterns"]] == ["rms_norm", "multi_axis_rope", "attention_bshd"]
    text = (live / "model.kernel.mlir").read_text(encoding="utf8")
    norm, = [line for line in text.splitlines() if "kernel.rms_norm" in line]
    assert f"tensor<10x{width}xbf16>" in norm and norm.endswith(f"-> tensor<10x{width}xf32>")
    assert text.count("kernel.multi_axis_rope") == text.count("kernel.flash_attention") == 1
    assert "kernel.transpose" not in text and "experimental_vxm" not in text


def test_invalid_inputs():
    x, gamma, positions, k, v = inputs()
    with pytest.raises(ValueError, match="epsilon"):
        head_rms_norm(x, gamma, float("nan"))
    with pytest.raises(ValueError, match="frequencies"):
        multi_axis_rope(k[0].float(), positions, 22, 10000.)
    with pytest.raises(ValueError, match="rotary base"):
        multi_axis_rope(k[0].float(), positions, 16, 1.)
    with pytest.raises(ValueError, match="positions"):
        multi_axis_rope(k[0].float(), positions[:-1], 16, 10000.)
    with pytest.raises(ValueError, match="BF16"):
        attention_bshd(k, k, v[:, :, :1])


def test_precision_and_graph_contracts():
    ep = torch.export.export(Head(), inputs())
    with pytest.raises(ValueError, match="bf16_qkp"):
        import_exported_program(ep)
    mul, = [n for n in ep.graph.nodes if n.target == torch.ops.aten.mul.Tensor
            and type(n.args[-1]) is float]
    mul.args = (mul.args[0], 0.5)
    with pytest.raises(ValueError, match="head scale"):
        import_exported_program(ep, attention_precision="bf16_qkp")


def test_shared_probability_rejected():
    class Shared(torch.nn.Module):
        def forward(self, q, k, v):
            scores = q.transpose(1, 2).float() @ k.transpose(1, 2).float().transpose(-2, -1)
            p = (scores * (q.shape[-1] ** -.5)).softmax(-1).bfloat16()
            result = (p.float() @ v.transpose(1, 2).float()).bfloat16().transpose(1, 2)
            return result, p

    k, v = inputs()[-2:]
    ep = torch.export.export(Shared(), (k.clone(), k, v))
    with pytest.raises(ValueError, match="shared attention_bshd intermediate"):
        import_exported_program(ep, attention_precision="bf16_qkp")


def test_projected_attention_keeps_w8_block_grid_and_accumulator(tmp_path):
    from ftlpu_frontend.block_linear import BlockLinear
    from frontend_projected_attention import ProjectedAttention

    gen = torch.Generator().manual_seed(231)
    projections = [BlockLinear.from_weight(torch.randn(n, k, generator=gen), 32)
                   for n, k in [(128, 96)] * 3 + [(96, 128)]]
    model = ProjectedAttention(projections, [torch.ones(64), torch.full((64,), 2.)],
                               heads=2, width=64, epsilon=1.e-6, frequencies=8, theta=10000.)
    position = torch.randn(7, 3, generator=gen)
    x = torch.randn(7, 96, generator=gen).bfloat16()
    out = tmp_path / "projected"
    export_model(model.eval(), out, example_inputs=(position, x), attention_precision="bf16_qkp",
                 materialize_inputs=True, verify_numerics=True, rtol=0, atol=0)
    abi = json.loads((out / "bindings.json").read_bytes())
    assert [p["kind"] for p in abi["patterns"]] == (
        ["block_linear", "rms_norm", "multi_axis_rope"] * 2
        + ["block_linear", "attention_bshd", "block_linear"])
    assert abi["patterns"][-1]["output_dtype"] == "f32"
    assert abi["outputs"][0]["kernel_type"] == "tensor<7x96xf32>"
    assert len((out / "inputs.txt").read_text().splitlines()) == len(abi["operands"])
    source = (out / "model.kernel.mlir").read_text(encoding="utf8")
    assert source.count("rhs_block_size=32:i64") == 4
    assert source.count('kind="cast"') == 3


def test_shared_kv_sinks_are_not_rounded_attention():
    from ftlpu_frontend.composites import shared_kv_attention

    class SharedKV(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("sinks", torch.linspace(-.75, .5, 4))

        def forward(self, q, kv):
            return shared_kv_attention(q, kv, self.sinks, query_position=3, window=2)

    model = SharedKV()
    q = torch.ones(1, 1, 4, 128, dtype=torch.bfloat16)
    kv = torch.ones(1, 4, 1, 128, dtype=torch.bfloat16)
    ep = torch.export.export(model, (q, kv), strict=False)
    module = import_exported_program(ep, attention_precision="bf16_qkp")
    assert [p["kind"] for p in module.abi["patterns"]] == ["dense_attention"]
    assert "attention_sinks=" in module.source and "sliding_window=2:i64" in module.source
    assert "query_position=3:i64" in module.source and "flash_attention" not in module.source
