"""Capture and independently replay the two local GLM-4 static prefill cases."""
import argparse
from pathlib import Path
import json
import hashlib
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids=input_ids, use_cache=False, return_dict=False)[0]


def capture(fixture, dest):
    from transformers import AutoModelForCausalLM

    dest.mkdir(parents=True, exist_ok=False)
    model = Logits(AutoModelForCausalLM.from_pretrained(
        fixture / "checkpoint", local_files_only=True, dtype=torch.float32,
        attn_implementation="eager")).eval()
    for i in range(2):
        ids = torch.from_numpy(np.load(fixture / f"input_ids_{i}.npy"))
        np.save(dest / f"ids{i}.npy", ids.numpy())
        np.save(dest / f"hf{i}.npy", model(ids).numpy())
    ep = torch.export.export(model, (ids,), strict=False)
    (dest / "graph.txt").write_text(str(ep.graph))
    torch.export.save(ep, dest / "model.pt2")


def replay(dest):
    ep = torch.export.load(dest / "model.pt2")
    module = ep.module()
    errors = []
    for i in range(2):
        expected = torch.from_numpy(np.load(dest / f"hf{i}.npy"))
        actual = module(torch.from_numpy(np.load(dest / f"ids{i}.npy")))
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        errors.append(float((actual - expected).abs().max()))
    (dest / "replay.json").write_text(json.dumps(dict(shape=list(actual.shape),
        dtype=str(actual.dtype), max_abs_errors=errors), indent=2))


def check_import(dest):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from ftlpu_frontend import import_exported_program

    ep = torch.export.load(dest / "model.pt2")
    # Probe logical weight transformations without publishing invalid Kernel IR.
    from ftlpu_frontend.importer import ImportContext, _model_region
    builder = ImportContext(ep, None).builder
    ids, = [n for n, spec in builder.bindings.placeholders.items() if spec.kind.name == "USER_INPUT"]
    outputs = next(n for n in ep.graph.nodes if n.op == "output").args[0]
    boundary, results, manifest = _model_region(ep, builder, [ids], outputs)
    assert boundary == "glm4_prefill"
    try:
        import_exported_program(ep)
    except ValueError as error:
        assert "ftlpu.kernel.embedding" in str(error), str(error)
    else:
        raise AssertionError("update this regression when Kernel embedding becomes available")
    assert manifest["decoder_layers"] == 2
    operands = builder.bindings.operands
    assert operands[0]["type"] == "tensor<1x32xi64>" and "file" not in operands[0]
    assert builder.types[results[0]] == "tensor<1x32x128xbf16>"
    assert len(operands) == 32
    covered = set()
    for row in operands[1:]:
        source, = row["sources"]
        key = source["name"]
        covered.add(key)
        w = ep.state_dict[key].detach()
        role = row["role"]
        if role.startswith("layer"):
            index, role = role.split("_", 1)
            assert f".layers.{index[5:]}." in key
        if role in ("q_w", "k_w", "q_b", "k_b"):
            lanes = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7, *range(8, 16)])
            w = w.reshape(-1, 16, *w.shape[1:])[:, lanes].reshape_as(w)
        if role in ("gate_w", "up_w"):
            w = w.chunk(2)[int(role == "up_w")]
        if "scale" in row:
            scale = float(w.abs().max()) / 127 or 1.0
            assert scale == row["scale"]
            w = (w / scale).round().clamp(-127, 127).to(torch.int8).T
        else:
            w = w.bfloat16()
        data = w.contiguous().view(torch.uint8).numpy().tobytes()
        assert data == builder.bindings.data[row["file"]]
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
    assert covered == set(ep.graph_signature.parameters)
    # Reverse the causal direction without changing ranks, dtypes or weights.
    le = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.le.Tensor)
    le.args = tuple(reversed(le.args))
    with TemporaryDirectory() as tmp:
        try:
            import_exported_program(ep)
        except ValueError as exc:
            rejection = str(exc)
        else:
            raise AssertionError("reversed causal mask accepted")
    print(json.dumps(dict(parameters=len(covered), files=len(operands)-1,
                          reversed_mask_rejection=rejection)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["capture", "replay", "check-import"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.no_grad():
        if args.mode == "capture":
            capture(args.fixture, args.directory)
        elif args.mode == "replay":
            replay(args.directory)
        else:
            check_import(args.directory)
