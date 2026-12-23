"""Check archived FX structure and optionally recapture local HF modules on CPU."""
import argparse
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ftlpu_frontend import import_exported_program
from ftlpu_frontend.capture import load_archive


def convert(path, dest):
    return import_exported_program(load_archive(path)).write(dest)


def files(directory):
    return {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}


def check_weights(bundle, historical, model):
    manifest = json.loads((bundle / "bindings.json").read_text())
    rows = manifest["operands"]
    assert [row["index"] for row in rows] == list(range(len(rows)))
    assert "file" not in rows[0]
    if model == "glm":
        old = json.loads((historical / "bindings.json").read_text())
        assert [r["role"] for r in rows] == list(old)
        for row in rows[1:]:
            role = row["role"]
            assert [s["name"] for s in row["sources"]] == [old[role]["source"]]
            assert row["type"] == old[role]["type"]
            assert row.get("scale") == old[role]["scale"]
            assert (bundle / row["file"]).read_bytes() == (historical / (role+".bin")).read_bytes()
        assert manifest["attributes"][0]["source"] == "rotary.inv_freq"
    else:
        expected = [["gate.weight"], ["experts.gate_up_proj"], ["experts.down_proj"],
                    ["shared_expert.gate_proj.weight", "shared_expert.up_proj.weight"],
                    ["shared_expert.down_proj.weight"], ["shared_expert_gate.weight"]]
        assert [[s["name"] for s in row["sources"]] for row in rows[1:]] == expected
        packed = b"".join((bundle / r["file"]).read_bytes() for r in rows[1:])
        tokens, width = map(int, re.fullmatch(r"tensor<(\d+)x(\d+)xbf16>", rows[0]["type"]).groups())
        assert packed == (historical / "operands0.bf16").read_bytes()[2*tokens*width:]
        assert (bundle / "model.kernel.mlir").read_text() == (historical / "model.kernel.mlir").read_text()


def run(root, model, work):
    archive = root / model / "capture.pt2"
    original = work / (model + "_original")
    convert(archive, original)
    check_weights(original, root / "kernel" / model, model)
    try:
        convert(archive, original)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing import was overwritten")
    ep = load_archive(archive)
    # Rename parameters, user input, and all computation nodes consistently
    # with the exported signature, leaving checkpoint keys intact.
    placeholders = iter(ep.graph_signature.input_specs)
    for i, n in enumerate(ep.graph.nodes):
        if n.op == "output":
            continue
        n.name = f"renamed_{i}"
        if n.op == "placeholder":
            n.target = n.name
            next(placeholders).arg.name = n.name
    out, = next(n for n in ep.graph.nodes if n.op == "output").args[0]
    ep.graph_signature.output_specs[0].arg.name = out.name
    ep.graph_module.recompile()
    renamed = work / (model + "_renamed.pt2")
    torch.export.save(ep, renamed)
    second = work / (model + "_renamed")
    convert(renamed, second)
    a, b = files(original), files(second)
    left, right = [json.loads(f.pop("bindings.json")) for f in (a, b)]
    assert a == b
    # User input names are part of the source ABI and should track the rename.
    right["operands"][0]["sources"][0]["name"] = left["operands"][0]["sources"][0]["name"]
    assert left == right

    if model == "moe":
        # Swap equal-shaped checkpoint operands. Kernel roles must follow the
        # linear/silu/multiply edges even when checkpoint keys suggest the opposite.
        by_target = {s.target: n for n, s in zip(
            (n for n in ep.graph.nodes if n.op == "placeholder"), ep.graph_signature.input_specs)}
        gate = by_target["shared_expert.gate_proj.weight"]
        up = by_target["shared_expert.up_proj.weight"]
        gate_use, = gate.users
        up_use, = up.users
        gate_use.replace_input_with(gate, up)
        up_use.replace_input_with(up, gate)
        swapped = work / "rewired_moe"
        swapped.mkdir()
        import_exported_program(ep).write(swapped)
        row = json.loads((swapped / "bindings.json").read_text())["operands"][4]
        assert [s["name"] for s in row["sources"]] == ["shared_expert.up_proj.weight", "shared_expert.gate_proj.weight"]
        data = (original / row["file"]).read_bytes()
        mid = len(data) // 2
        assert (swapped / row["file"]).read_bytes() == data[mid:] + data[:mid]
        # Same operator inventory and shapes, but the up expert now supplies the gate.
        node = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.chunk.default)
        part = next(n for n in node.users if n.args[1] == 0)
        part.args = (node, 1)
    else:
        # Same slice operator and output size, wrong parity in rotary pairing.
        node = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.slice.Tensor
                    and len(n.args) == 5 and n.args[2] == 1)
        node.args = (*node.args[:2], 0, *node.args[3:])
    try:
        import_exported_program(ep)
    except ValueError as exc:
        print(f"{model}: changed semantics rejected ({exc})")
    else:
        raise AssertionError("changed graph was accepted")
    print(f"{model}: source mapping, packed weights and renamed .pt2 passed")


def check_pipeline(fixture, work):
    """Exercise v2 capture, Kernel export, sealing and rejection of altered weights."""
    from transformers import AutoModelForCausalLM
    from export_ir_frontend_probe import GlmLayer
    from ftlpu_frontend.bundle import validate_bundle
    from ftlpu_frontend.pipeline import export_model

    checkpoint = fixture / "checkpoint"
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.float32, attn_implementation="eager").eval()
    entry = GlmLayer(model).eval()
    x = torch.ones(1, 32, model.config.hidden_size)
    bundle = work / "capture"
    manifest = export_model(entry, bundle, example_inputs=(x,), verify_numerics=True)
    assert validate_bundle(bundle) == manifest
    index = manifest["kernel"]
    assert index["boundary"] == "glm4_decoder"
    assert "ftlpu.kernel.rope" in (bundle / index["mlir"]).read_text()
    replay = import_exported_program(load_archive(bundle / "capture.pt2"))
    assert replay.source == (bundle / index["mlir"]).read_text()
    assert replay.abi == json.loads((bundle / index["bindings"]).read_text())
    weight = bundle / "weights/q_w.bin"
    weight.write_bytes(weight.read_bytes()[1:])
    try:
        validate_bundle(bundle)
    except ValueError as error:
        assert "Kernel weight" in str(error)
    else:
        raise AssertionError("truncated FX weight accepted")
    print("FX v2 capture, numerical replay, boundary and binding validation passed")


def check_moe_pipeline(fixture, work):
    from unittest.mock import patch
    from export_hf_moe import load_moe_layer, load_hidden
    from ftlpu_frontend.pipeline import export_model
    from ftlpu_frontend.capture import load_saved_program

    block = load_moe_layer(fixture, fixture / "layer.safetensors")
    block.experts.config._experts_implementation = "grouped_mm"
    x = load_hidden(fixture / "hidden.bf16", block.gate.weight.shape[-1])
    bundle = work / "moe_capture"
    # HF's CPU dispatch predicate tries to read a FakeTensor pointer during export.
    with patch("transformers.integrations.moe._can_use_grouped_mm", return_value=False):
        manifest = export_model(block, bundle, example_inputs=(x,), verify_numerics=True)
    with torch.no_grad():
        torch.testing.assert_close(load_saved_program(bundle, manifest)(x), block(x), rtol=1e-4, atol=1e-5)
    assert manifest["kernel"]["boundary"] == "qwen3_next_moe"
    assert "ftlpu.kernel.moe" in (bundle / manifest["kernel"]["mlir"]).read_text()
    print("Qwen3-Next standalone HF block capture and FX v2 replay passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_root", type=Path)
    parser.add_argument("--glm-fixture", type=Path, help="also exercise HF v2 export with this local checkpoint")
    parser.add_argument("--moe-fixture", type=Path, help="also exercise HF v2 export of a local MoE block")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        for model in ("glm", "moe"):
            run(args.fixture_root, model, Path(tmp))
        if args.glm_fixture:
            check_pipeline(args.glm_fixture, Path(tmp))
        if args.moe_fixture:
            check_moe_pipeline(args.moe_fixture, Path(tmp))
