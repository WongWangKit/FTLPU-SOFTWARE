"""Round-trip a local torch.export archive without loading a model hub."""
import argparse
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler/tools"))
sys.path.insert(0, str(ROOT))
from ftlpu_frontend import export_model
from tools.run_saved_hf_bundle import run_saved_bundle


def check_archive(backend_tool=None, *, version=2):
    with tempfile.TemporaryDirectory() as temp:
        rows, width, outputs, dtype = ((32, 64, 32, torch.bfloat16) if backend_tool
                                        else (2, 8, 4, torch.float32))
        model = torch.nn.Linear(width, outputs, dtype=dtype).eval()
        model.config = SimpleNamespace(model_type="linear")
        x = torch.ones(rows, width, dtype=dtype)
        folder = Path(temp) / "bundle"
        manifest = export_model({
            "model": temp, "entry": "example:linear",
            "load_options": {"use_safetensors": False},
            "inputs": [{"name": "input", "shape": list(x.shape),
                        "dtype": str(dtype).removeprefix("torch."), "fill": 1}],
        }, folder, loaded_model=model, prepared_entry=model, inputs_override=(x,),
            verify_numerics=True, backend_tool=backend_tool, bundle_version=version,
            backend_pipeline="ftlpu-kernel-to-plan")
        assert manifest["schema_version"] == version
        assert len(manifest["tensors"]) == 2
        if version == 1:
            assert (folder / "functions/forward.pt2").is_file()
            assert "ftlpu.kernel.matmul" in (folder / "functions/forward.mlir").read_text()
        else:
            assert (folder / "capture.pt2").is_file()
        assert run_saved_bundle(folder)["max_absolute_errors"] == [0.]
        if backend_tool:
            assert "ftlpu.kernel.matmul" in (folder / "kernel/kernel.mlir").read_text()
            assert "ftlpu.plan" in (folder / "backend.mlir").read_text()
        print("torch.export archive replay passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-tool", type=Path, help="also check BF16 Linear through Plan")
    args = parser.parse_args()
    check_archive(version=1)
    check_archive()
    if args.backend_tool:
        check_archive(args.backend_tool)
