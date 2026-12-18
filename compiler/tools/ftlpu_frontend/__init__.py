"""Model importers. Import ftlpu_frontend.aten for the direct torch.export path."""

from .pipeline import export_model

__all__ = ["export_model"]
