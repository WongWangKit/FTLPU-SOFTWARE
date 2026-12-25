"""Static torch.chunk views, tuple users and the two BF16 gate boundaries."""
import operator
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ftlpu_frontend import import_exported_program


class PackedGate(torch.nn.Module):
    def __init__(self, gate_first=False, share=False):
        super().__init__()
        self.gate_first = gate_first
        self.share = share

    def forward(self, x):
        left, right = x.chunk(2, dim=-1)
        gate, up = (left, right) if self.gate_first else (right, left)
        y = torch.nn.functional.silu(gate) * up
        return (y, gate) if self.share else y


@pytest.mark.parametrize("gate_first", [False, True])
def test_packed_gate_archive_and_roles(tmp_path, gate_first):
    x = torch.arange(-192, 192, dtype=torch.bfloat16).reshape(3, 128)
    module = PackedGate(gate_first)
    ep = torch.export.export(module, (x,))
    archive = tmp_path / "gate.pt2"
    torch.export.save(ep, archive)
    loaded = torch.export.load(archive)
    assert torch.equal(loaded.module()(x), module(x))
    assert not torch.equal(module(x), PackedGate(not gate_first)(x))
    live = import_exported_program(ep)
    assert live.source == import_exported_program(loaded).source
    assert live.abi["patterns"][0]["kind"] == "packed_swiglu"
    assert live.source.count("kernel.transpose") == 1
    assert live.source.count("kernel.slice_rows") == 2
    assert "tensor<2x192xbf16>" in live.source
    assert live.source.count("kernel.vector_alu") == 2
    # Follow the actual operands back to the two slices. Gate is not
    # necessarily the first half of the input.
    lines = {line.split(" = ")[0].strip(): line for line in live.source.splitlines() if " = " in line}
    def operands(line):
        return line.split("(", 1)[1].split(")", 1)[0].split(", ")

    silu, = [key for key, line in lines.items() if 'kind="silu"' in line]
    product, = [line for line in lines.values() if 'kind="multiply"' in line]
    assert product.endswith("-> tensor<3x64xbf16>") and "ftlpu.vector_require_fp32" in product
    assert lines[silu].endswith("-> tensor<3x64xbf16>")
    active, up = operands(product)
    assert active == silu
    gate = operands(lines[silu])[0]
    for value, index in ((gate, int(not gate_first)), (up, int(gate_first))):
        part, = operands(lines[value])
        assert f"offset={index}:i64" in lines[part]


def test_independent_bf16_gate_uses_the_same_rounding_contract():
    class Independent(torch.nn.Module):
        def forward(self, up, gate):
            return up * torch.nn.functional.silu(gate)

    inputs = tuple(torch.randn(8, 320).bfloat16() for _ in range(2))
    kernel = import_exported_program(torch.export.export(Independent(), inputs))
    assert kernel.abi["patterns"][0]["kind"] == "swiglu"
    assert kernel.source.count("kernel.vector_alu") == 2
    assert 'kind="silu"' in kernel.source and 'kind="multiply"' in kernel.source
    assert kernel.source.count("ftlpu.vector_require_fp32") == 1


def test_shared_chunk_or_fp32_keeps_ordinary_operators():
    for module, dtype in [(PackedGate(share=True), torch.bfloat16), (PackedGate(), torch.float32)]:
        x = torch.ones(2, 128, dtype=dtype)
        ir = import_exported_program(torch.export.export(module, (x,))).source
        assert "kernel.swish" in ir and "kernel.elementwise" in ir
        assert "kernel.vector_alu" not in ir


def test_chunk_fewer_results_and_unused_projections():
    class Fewer(torch.nn.Module):
        def forward(self, x):
            return x.chunk(3)

    class Last(torch.nn.Module):
        def forward(self, x):
            return x.chunk(3, dim=1)[-1]

    x = torch.randn(4, 32)
    kernel = import_exported_program(torch.export.export(Fewer(), (x,)))
    assert [r["export_shape"] for r in kernel.abi["outputs"]] == [[2, 32], [2, 32]]
    assert "offset=2:i64" in kernel.source
    assert "kernel.transpose" not in kernel.source
    kernel = import_exported_program(torch.export.export(Last(), (torch.randn(2, 7, 32),)))
    assert kernel.abi["outputs"][0]["export_shape"] == [2, 1, 32]
    assert kernel.source.count("kernel.slice_rows") == 1
    assert "offset=6:i64" in kernel.source


def test_unequal_chunk_restores_leading_and_trailing_axes():
    class Parts(torch.nn.Module):
        def forward(self, x):
            return x.chunk(3, dim=-2)

    x = torch.randn(2, 7, 32)
    kernel = import_exported_program(torch.export.export(Parts(), (x,)))
    assert [r["export_shape"] for r in kernel.abi["outputs"]] == [[2, 3, 32], [2, 3, 32], [2, 1, 32]]
    assert kernel.source.count("kernel.transpose") == 3
    assert all(f"offset={i}:i64" in kernel.source for i in (0, 3, 6))


def test_reject_inconsistent_tuple_metadata_and_out_of_range_index():
    ep = torch.export.export(PackedGate(), (torch.randn(2, 128),))
    chunk, = [n for n in ep.graph.nodes if n.target == torch.ops.aten.chunk.default]
    item = next(n for n in ep.graph.nodes if n.target == operator.getitem)
    old = item.args
    item.args = (chunk, 2)
    with pytest.raises(ValueError, match="in-range getitem"):
        import_exported_program(ep)
    item.args = old
    values = chunk.meta["val"]
    chunk.meta["val"] = values[:1]
    with pytest.raises(ValueError, match="chunk result count"):
        import_exported_program(ep)
    chunk.meta["val"] = (torch.randn(2, 32), values[1])
    with pytest.raises(ValueError, match="invalid exported type"):
        import_exported_program(ep)
