"""Trusted torch.export archive I/O, independent of conversion policy."""
from pathlib import Path


def load_archive(archive):
    import torch
    # Only the grouped-mm captures depend on the optional Transformers integration.
    try:
        import transformers.integrations.moe  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name not in ("transformers", "transformers.integrations", "transformers.integrations.moe"):
            raise
    return torch.export.load(archive)


def load_saved_program(root, manifest=None):
    import torch
    if manifest is not None and manifest["schema_version"] == 2:
        if manifest.get("kernel", manifest.get("fx_kernel", {})).get("boundary") == "qwen3_next_moe":
            return load_archive(root / manifest["capture_archive"]).module()
        return torch.export.load(root / manifest["capture_archive"]).module()
    return torch.export.load(Path(root) / "functions" / "forward.pt2").module()
