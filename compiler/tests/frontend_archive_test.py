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


def check_archive(backend_tool=None):
    with tempfile.TemporaryDirectory() as temp:
        rows, width, outputs, dtype = ((32, 64, 32, torch.bfloat16) if backend_tool
                                        else (2, 8, 4, torch.float32))
        model = torch.nn.Linear(width, outputs, dtype=dtype).eval()
        model.config = SimpleNamespace(model_type="linear")
        x = torch.ones(rows, width, dtype=dtype)
        folder = Path(temp) / "bundle"
        manifest = export_model(model, folder, example_inputs=(x,), verify_numerics=True,
                                backend_tool=backend_tool,
                                backend_pipeline="ftlpu-kernel-to-plan" if backend_tool else "ftlpu-verify-kernel")
        assert manifest["schema_version"] == 2 and len(manifest["tensors"]) == 2
        assert (folder / "model.kernel.mlir").is_file() and (folder / "capture.pt2").is_file()
        assert run_saved_bundle(folder)["max_absolute_errors"] == [0.]
        if backend_tool:
            assert "ftlpu.kernel.matmul" in (folder / "model.kernel.mlir").read_text()
            assert "ftlpu.plan" in (folder / "backend.mlir").read_text()
            replay = Path(temp) / "replay"
            export_model(folder / "capture.pt2", replay, backend_tool=backend_tool,
                         backend_pipeline="ftlpu-kernel-to-plan")
            assert (replay / "bound.kernel.mlir").is_file()
            assert (replay / "backend.mlir").read_bytes() == (folder / "backend.mlir").read_bytes()
        print("torch.export archive replay passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-tool", type=Path, help="also check BF16 Linear through Plan")
    args = parser.parse_args()
    check_archive()
    if args.backend_tool:
        check_archive(args.backend_tool)
