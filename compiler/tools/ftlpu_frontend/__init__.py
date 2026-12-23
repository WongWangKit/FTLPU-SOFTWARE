"""Public model and ExportedProgram entry points. CLI help needs no PyTorch."""
from .pipeline import export_model

__all__ = ["export_model", "import_exported_program"]


def __getattr__(name):
    if name == "import_exported_program":
        from .importer import import_exported_program
        return import_exported_program
    raise AttributeError(name)
