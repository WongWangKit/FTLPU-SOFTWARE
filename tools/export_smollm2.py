#!/usr/bin/env python3
"""Export SmolLM2 to capture.pt2 with the shared SmolLM2 entry point."""

if __package__:
    from . import export_smollm2_program as program
else:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import export_smollm2_program as program


def __getattr__(name):
    return getattr(program, name)


def parse_args():
    return program.parse_args(bundle_version=2)


def main():
    program.main(bundle_version=2)


if __name__ == "__main__":
    main()
