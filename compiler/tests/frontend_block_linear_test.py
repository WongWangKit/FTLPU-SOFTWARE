"""Check the explicit W8 block contract from torch.export through verified Kernel IR."""
import json
from pathlib import Path
import re
import sys

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler/tools"))
from ftlpu_frontend import export_model, import_exported_program
from ftlpu_frontend.block_linear import BlockLinear, direct_silu
from ftlpu_frontend.bundle import validate_bundle
from ftlpu_frontend.pipeline import backend_arguments


def test_only_explicit_backend_settings(tmp_path):
    path = tmp_path / "target config.json"
    with pytest.raises(ValueError, match="missing backend target"):
        backend_arguments("ftlpu_opt", {"target_config": path})
    path.write_text("{}")
    args = backend_arguments("ftlpu_opt", dict(target_config=path, sxm_architecture="fifo",
                                               icu_compression="raw-macro", mxm_execution="ws"))
    assert args == ["--target-config", path.resolve().as_posix(), "--sxm-architecture", "fifo",
                    "--icu-compression", "raw-macro", "--mxm-execution", "ws"]
    assert backend_arguments("ftlpu_opt", {"projection_paging": "bandwidth"}) == [
        "--projection-paging", "bandwidth"]
    with pytest.raises(ValueError, match="invalid backend option"):
        backend_arguments("ftlpu_opt", {"projection_paging": "--output"})
    with pytest.raises(ValueError, match="unsupported backend option"):
        backend_arguments("ftlpu_opt", {"output": "reserved.mlir"})
    with pytest.raises(ValueError, match="invalid backend option"):
        backend_arguments("ftlpu_opt", {"mxm_execution": "--output"})


@pytest.mark.parametrize("block", [32, 320])
def test_partial_blocks_keep_n_major_scales_and_kn_codes(tmp_path, block):
    n, k = block + 3, 2 * block + 5
    codes = (torch.arange(n * k).reshape(n, k) % 255 - 127).to(torch.int8)
    scales = torch.tensor([[.01001, .03002, .04637], [.07314, .1147, .1963]], dtype=torch.float32)
    layer = BlockLinear(codes, scales, block).eval()
    # Select actual columns on both sides of each K boundary, including the last partial tile.
    cols = torch.tensor([0, block - 1, block, 2 * block - 1, 2 * block, k - 1])
    x = torch.zeros(len(cols), k, dtype=torch.bfloat16)
    x[torch.arange(len(cols)), cols] = 1
    grid = scales[torch.arange(n)[:, None] // block, cols // block]
    values = codes[:, cols].float()
    expected = (values * grid.bfloat16().float()).bfloat16().T
    assert torch.equal(layer(x), expected)
    assert not torch.equal(expected, (values * grid).bfloat16().T)

    out = tmp_path / "live"
    export_model(layer, out, example_inputs=(x,), verify_numerics=True, rtol=0, atol=0)
    replay = tmp_path / "archive"
    export_model(out / "capture.pt2", replay)
    live, saved = validate_bundle(out), validate_bundle(replay)
    assert saved["kernel"] == live["kernel"]
    assert live["numerics"]["captured_block_linear"] == saved["numerics"]["captured_block_linear"]
    assert live["numerics"]["captured_block_linear"][0]["block"] == block
    abi = json.loads((out / "bindings.json").read_bytes())
    user, weight = abi["operands"]
    assert user["kind"] == "USER_INPUT"
    assert weight["type"] == f"tensor<{k}x{n}xi8>"
    assert weight["block_size"] == block and weight["scale_shape"] == [2, 3]
    assert [s["name"] for s in weight["sources"]] == ["codes", "scales"]
    assert (out / weight["file"]).read_bytes() == codes.T.contiguous().numpy().tobytes()
    ir = (out / "model.kernel.mlir").read_text(encoding="utf8")
    mm, = [line for line in ir.splitlines() if "kernel.matmul" in line]
    assert mm.endswith(f"-> tensor<{len(cols)}x{n}xf32>")
    raw = re.search(r"rhs_block_scales\s*=\s*array<f32:\s*([^>]+)>", mm)
    assert raw
    parsed = torch.tensor(list(map(float, raw[1].split(","))), dtype=torch.float32)
    assert torch.equal(parsed, scales.flatten())
    cast, = [line for line in ir.splitlines() if "kernel.vector_alu" in line]
    assert 'kind="cast"' in cast and cast.endswith(f"-> tensor<{len(cols)}x{n}xbf16>")


def test_plain_bf16_linear_is_not_quantized():
    layer = torch.nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    x = torch.ones(2, 64, dtype=torch.bfloat16)
    kernel = import_exported_program(torch.export.export(layer, (x,)))
    assert "rhs_block_scales" not in kernel.source and 'mxm_precision="bf16"' in kernel.source
    assert kernel.abi["operands"][0]["type"] == "tensor<32x64xbf16>"
    assert kernel.abi["outputs"][0]["kernel_type"] == "tensor<2x32xbf16>"


@pytest.mark.parametrize("n,k", [(32, 32), (33, 32), (32, 33)])
def test_full_and_single_axis_crops(n, k):
    # Depending on torch.export, an entirely aligned crop can be aten.alias.
    scales = torch.ones((n + 31) // 32, (k + 31) // 32)
    layer = BlockLinear(torch.ones(n, k, dtype=torch.int8), scales, 32)
    ep = torch.export.export(layer, (torch.ones(1, k, dtype=torch.bfloat16),))
    kernel = import_exported_program(ep)
    assert kernel.abi["operands"][1]["type"] == f"tensor<{k}x{n}xi8>"
    assert kernel.abi["outputs"][0]["kernel_type"] == f"tensor<1x{n}xbf16>"
    assert kernel.source.count("rhs_block_scales") == 1


def test_reject_invalid_scale_grid():
    codes = torch.ones(33, 64, dtype=torch.int8)
    with pytest.raises(ValueError, match="scale"):
        BlockLinear(codes, torch.ones(2, 1), 32)
    with pytest.raises(ValueError, match="scale"):
        BlockLinear(codes, torch.ones(2, 2, dtype=torch.bfloat16), 32)


@pytest.mark.parametrize("block,half,width", [(32, 32, 32), (32, 32, 35), (32, 33, 32),
                                               (32, 33, 35), (320, 576, 320)])
def test_independent_halves_preserve_each_scale_tail(block, half, width):
    codes = torch.ones(2 * half, width, dtype=torch.int8)
    rows, cols = (half + block - 1) // block, (width + block - 1) // block
    scales = torch.arange(1, 2 * rows * cols + 1, dtype=torch.float32).view(2 * rows, cols)
    layer = BlockLinear(codes, scales, block, independent_halves=True)
    x = torch.zeros(2, width, dtype=torch.bfloat16)
    x[0, 0] = x[1, -1] = 1
    ids = torch.arange(half) // block
    expected = scales[torch.cat([ids, ids + rows])][:, [0, -1]].T.bfloat16()
    assert torch.equal(layer(x), expected)
    kernel = import_exported_program(torch.export.export(layer, (x,)))
    assert kernel.source.count("ftlpu.rhs_independent_halves") == 1
    assert kernel.abi["operands"][1]["independent_halves"] is True
    assert kernel.abi["operands"][1]["scale_shape"] == [2 * rows, cols]
    if half % block and 2 * rows == (2 * half + block - 1) // block:
        # Equal grid sizes do not imply equal scale selection.
        joint = BlockLinear(codes, scales, block)
        assert not torch.equal(joint(x), expected)
        ordinary = import_exported_program(torch.export.export(joint, (x,)))
        assert "ftlpu.rhs_independent_halves" not in ordinary.source


@pytest.mark.parametrize("block,half,k", [(32, 33, 34), (320, 576, 321)])
def test_from_weight_preserves_joint_and_independent_grids(block, half, k):
    from block_weight_quantization import quantize

    matrix = (torch.arange(2 * half * k).reshape(-1, k) % 47 - 23).bfloat16()
    matrix[half:] *= 4
    joint = BlockLinear.from_weight(matrix, block)
    separate = BlockLinear.from_weight(matrix, block, independent_halves=True)
    assert not torch.equal(joint.codes, separate.codes)
    for layer, groups in ((joint, 1), (separate, 2)):
        expected = [quantize(piece.float().numpy(), block) for piece in matrix.chunk(groups, 0)]
        assert torch.equal(layer.codes, torch.cat([torch.from_numpy(w.T) for w, _ in expected]))
        assert torch.equal(layer.scales, torch.cat([torch.from_numpy(s) for _, s in expected]))


def test_invalid_independent_grid_is_not_silently_accepted():
    with pytest.raises(ValueError, match="even output"):
        BlockLinear(torch.ones(65, 32, dtype=torch.int8), torch.ones(3, 1), 32, independent_halves=True)
    with pytest.raises(ValueError, match="scale grid"):
        BlockLinear(torch.ones(66, 32, dtype=torch.int8), torch.ones(3, 1), 32, independent_halves=True)
    with pytest.raises(ValueError, match="finite"):
        BlockLinear.from_weight(torch.tensor([[float("nan")]]), 32)


def test_direct_gate_with_independent_scales_replays_from_pt2(tmp_path):
    class Gated(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = BlockLinear(torch.ones(180, 32, dtype=torch.int8),
                                     torch.arange(1, 7, dtype=torch.float32).view(6, 1) / 8,
                                     32, independent_halves=True)
            self.last = BlockLinear(torch.ones(32, 90, dtype=torch.int8), torch.ones(1, 3), 32)

        def forward(self, x):
            up, gate = self.first(x).chunk(2, dim=-1)
            return self.last(direct_silu(gate) * up)

    model = Gated().eval()
    x = torch.eye(32, dtype=torch.bfloat16)
    live, replay = tmp_path / "live", tmp_path / "archive"
    export_model(model, live, example_inputs=(x,), verify_numerics=True, rtol=0, atol=0)
    export_model(live / "capture.pt2", replay)
    for folder in (live, replay):
        validate_bundle(folder)
    assert (live / "model.kernel.mlir").read_bytes() == (replay / "model.kernel.mlir").read_bytes()
    abi = json.loads((live / "bindings.json").read_bytes())
    archived = json.loads((replay / "bindings.json").read_bytes())
    # torch.export.load may rename the tuple-producing FX node. Keep real
    # debug names in the source map, compare all tensor and operation data.
    archived["origins"] = {k: v.replace("chunk_default", "chunk") for k, v in archived["origins"].items()}
    assert abi == archived
    first, act, last = abi["patterns"]
    assert first["independent_halves"] is True and "independent_halves" not in last
    assert act["kind"] == "packed_swiglu" and act["silu_algorithm"] == "direct_sigmoid"
    ir = (live / "model.kernel.mlir").read_text(encoding="utf8")
    assert ir.count("ftlpu.rhs_independent_halves") == 1
    assert "experimental_vxm" not in ir and "projection_consumer_overlap" not in ir
    silu, = [line for line in ir.splitlines() if 'kind="silu"' in line]
    product, = [line for line in ir.splitlines() if 'kind="multiply"' in line]
    assert 'ftlpu.silu_algorithm="direct_sigmoid"' in silu and "ftlpu.vector_require_fp32" in product
    assert all(line.endswith("-> tensor<32x90xbf16>") for line in (silu, product))


def test_direct_silu_rounds_before_multiplication():
    gate = torch.linspace(-9, 9, 257).bfloat16()
    up = torch.tensor(1.375, dtype=torch.bfloat16)
    active = gate.float() * torch.sigmoid(gate.float())
    assert torch.equal(direct_silu(gate), active.bfloat16())
    assert not torch.equal(direct_silu(gate) * up, (active * up).bfloat16())
    with pytest.raises(ValueError, match="BF16"):
        direct_silu(gate.float())


def test_direct_gate_cannot_swallow_an_extra_sigmoid_reader():
    class Shared(torch.nn.Module):
        def forward(self, x):
            up, gate = x.chunk(2, -1)
            wide = gate.float()
            intermediate = torch.sigmoid(wide)
            return (wide * intermediate).bfloat16() * up, intermediate

    example = torch.ones(2, 64, dtype=torch.bfloat16)
    program = torch.export.export(Shared(), (example,))
    from ftlpu_frontend.patterns.local import regions
    roots, hidden = regions(list(program.graph.nodes))
    assert not any(kind == "packed_swiglu" for kind, _, _ in roots.values())
    assert not any(node.target == torch.ops.aten.sigmoid.default for node in hidden)


def test_reject_nonpositive_or_unrepresentable_effective_scale():
    layer = BlockLinear(torch.ones(32, 32, dtype=torch.int8), torch.ones(1, 1), 32)
    ep = torch.export.export(layer, (torch.ones(1, 32, dtype=torch.bfloat16),))
    for bad in (0, -1, float("nan"), float("inf"), 2.0 ** -140, torch.finfo(torch.float32).max):
        ep.state_dict["scales"].fill_(bad)
        with pytest.raises(ValueError, match="scale"):
            import_exported_program(ep)


def test_reject_ambiguous_block_width():
    # 256 and 320 give the same grid here, but assign different rows to the second scale.
    codes = torch.ones(500, 240, dtype=torch.int8)
    x = torch.ones(2, 240, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="block"):
        layer = BlockLinear(codes, torch.tensor([[.25], [.5]]), 256)
        import_exported_program(torch.export.export(layer, (x,)))


@pytest.mark.parametrize("source", ["codes", "scales"])
def test_shared_raw_tensor_cannot_disappear_into_a_weight(source):
    class ExposeTensor(BlockLinear):
        def forward(self, x):
            return super().forward(x), getattr(self, source)

    layer = ExposeTensor(torch.ones(32, 32, dtype=torch.int8), torch.ones(1, 1), 32)
    ep = torch.export.export(layer, (torch.ones(1, 32, dtype=torch.bfloat16),))
    with pytest.raises(ValueError, match="shared raw weight or scale"):
        import_exported_program(ep)


def test_shared_dequantized_weight_cannot_be_consumed_twice():
    class TwoReaders(BlockLinear):
        def forward(self, x):
            scale = self.scales.bfloat16().float().repeat_interleave(32, 0).repeat_interleave(32, 1)
            weight = (self.codes.float() * scale).bfloat16()
            return torch.nn.functional.linear(x, weight), torch.nn.functional.linear(x + x, weight)

    layer = TwoReaders(torch.ones(32, 32, dtype=torch.int8), torch.ones(1, 1), 32)
    ep = torch.export.export(layer, (torch.ones(1, 32, dtype=torch.bfloat16),))
    with pytest.raises(ValueError, match="shared block dequantization intermediate"):
        import_exported_program(ep)


def test_runtime_scale_cannot_be_frozen_as_an_attribute():
    class RuntimeScale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("codes", torch.ones(32, 32, dtype=torch.int8))

        def forward(self, x, scale):
            grid = scale.bfloat16().float().repeat_interleave(32, 0).repeat_interleave(32, 1)
            return torch.nn.functional.linear(x, (self.codes.float() * grid).bfloat16())

    args = torch.ones(2, 32, dtype=torch.bfloat16), torch.ones(1, 1)
    with pytest.raises(ValueError, match="must be captured constants"):
        import_exported_program(torch.export.export(RuntimeScale(), args))


def test_block_linear_float_accumulator(tmp_path):
    class Wide(torch.nn.Module):
        def __init__(self):
            super().__init__()
            rng = torch.Generator().manual_seed(276)
            self.proj = BlockLinear.from_weight(torch.randn(33, 29, generator=rng), 32)

        def forward(self, x):
            return self.proj(x, output_dtype=torch.float32)

    layer = Wide()
    x = torch.randn(17, 29, generator=torch.Generator().manual_seed(91)).bfloat16()
    out = tmp_path / "wide"
    export_model(layer, out, example_inputs=(x,), verify_numerics=True, rtol=0, atol=0)
    ir = (out / "model.kernel.mlir").read_text(encoding="utf8")
    assert ir.count("ftlpu.kernel.matmul") == 1 and "ftlpu.kernel.vector_alu" not in ir
    assert "tensor<17x33xf32>" in ir and "rhs_block_scales" in ir
    scales = layer.proj.scales.bfloat16().float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    rounded = (layer.proj.codes.float() * scales[:33, :29]).bfloat16()
    assert torch.equal(layer(x), torch.nn.functional.linear(x.float(), rounded.float()))
    assert not torch.equal(layer(x), layer.proj(x).float())
    with pytest.raises(ValueError, match="BF16 activation"):
        layer(x.float())
    with pytest.raises(ValueError, match="BF16 or FP32"):
        layer.proj(x, output_dtype=torch.float16)


def test_grouped_fp8_does_not_select_w8_accumulator():
    codes = torch.ones(128, 64).to(torch.float8_e4m3fn)
    scales = torch.ones(4, 2).to(torch.float8_e8m0fnu)
    layer = BlockLinear(codes, scales, 32, groups=2)
    x = torch.ones(8, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="ungrouped INT8"):
        layer(x, output_dtype=torch.float32)
    module = import_exported_program(torch.export.export(layer, (x,), strict=False))
    assert module.abi["patterns"][0]["kind"] == "block_fp8_projection"
    assert module.abi["patterns"][0]["groups"] == 2
    assert module.abi["outputs"][0]["kernel_type"] == "tensor<8x128xbf16>"
