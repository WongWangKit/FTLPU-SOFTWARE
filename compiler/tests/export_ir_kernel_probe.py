"""Replay historical fixture checks using the production .pt2 importer."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ftlpu_frontend import import_exported_program
from ftlpu_frontend.capture import load_archive
from ftlpu_frontend.patterns.matcher import match
from ftlpu_frontend.patterns.transformer import moe_pattern


def prepare_cases(ep, source, dest, boundary):
    manifest = json.loads((dest / "bindings.json").read_text())
    operands = manifest["operands"]
    for i, path in enumerate(sorted(source.glob("input[0-9].npy"))):
        x = torch.from_numpy(np.load(path)).bfloat16()
        data = x.contiguous().view(torch.int16).numpy().tobytes()
        if boundary == "glm":
            case = dest / f"case{i}.bin"
            case.write_bytes(data)
            files = [case, *(dest / row["file"] for row in operands[1:])]
            (dest / f"inputs{i}.txt").write_text("\n".join(p.as_posix() for p in files) + "\n")
            continue
        with (dest / f"operands{i}.bf16").open("wb") as stream:
            stream.write(data)
            for row in operands[1:]:
                stream.write((dest / row["file"]).read_bytes())
        refs = {}
        pattern = moe_pattern(*x.shape, diagnostics=refs)
        output, = next(n for n in ep.graph.nodes if n.op == "output").args[0]
        _, matched = match(pattern, output)
        interp = torch.fx.Interpreter(ep.graph_module, garbage_collect_values=False)
        values = [x if s.kind.name == "USER_INPUT" else ep.state_dict[s.target]
                  for s in ep.graph_signature.input_specs]
        (result,) = interp.run(*values)
        hf = np.load(source / f"hf{i}.npy").reshape(result.shape)
        np.testing.assert_array_equal(result.float().numpy(), hf)
        obs = {role: interp.env[matched[expr]] for role, expr in refs.items()}
        ids, logits = obs["ids"], obs["logits"]
        np.savez(dest / f"reference{i}.npz", experts=logits.shape[1], ids=ids.numpy(),
                 logits=logits.gather(1, ids).float().numpy(), weights=obs["weights"].float().numpy(),
                 shared=obs["shared"].flatten().float().numpy(), output=hf.reshape(-1, hf.shape[-1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("glm", "moe"))
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    ep = load_archive(args.source / "capture.pt2")
    args.dest.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        import_exported_program(ep).write(args.dest)
        prepare_cases(ep, args.source, args.dest, args.model)
