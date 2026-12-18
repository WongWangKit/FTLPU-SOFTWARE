#!/usr/bin/env python3
"""Export a single-file torch.export capture using the shared HF entry point."""
if __package__:
    from .export_hf_program import main as export_program
else:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_hf_program import main as export_program


def main():
    export_program(bundle_version=2, pipeline="ftlpu-kernel-to-plan")


if __name__ == "__main__":
    main()
