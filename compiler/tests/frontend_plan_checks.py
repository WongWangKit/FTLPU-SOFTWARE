"""Shared helpers for testing rejection of invalid Kernel and Plan inputs."""
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def replace_once(text, pattern, replacement):
    changed, count = re.subn(pattern, replacement, text)
    if count != 1 or changed == text:
        raise ValueError(f"expected exactly one change for {pattern!r}, got {count}")
    return changed


def remove_unit(text, attribute):
    if "{"+attribute+"," in text:
        return replace_once(text, r"(?<=\{)" + re.escape(attribute) + r",\s*", "")
    return replace_once(text, r",\s*" + re.escape(attribute) + r"(?=\s*[,}])", "")


def check_rejected(command, name, source, diagnostic, *, kernel_input=None):
    with TemporaryDirectory(prefix="invalid-" + name + "-") as temp:
        folder = Path(temp).resolve()
        path, output = folder / "input.mlir", folder / "output.mlir"
        path.write_text(source, encoding="utf8")
        args = [*command, "--input", str(path), "--output", str(output)]
        if kernel_input is None:
            args.extend(["--pipeline", "ftlpu-kernel-to-plan"])
        else:
            args.extend(["--pipeline", "ftlpu-plan-to-tensor", "--kernel-input", str(kernel_input)])
        env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
        result = subprocess.run(args, cwd=folder, env=env, capture_output=True, encoding="utf8", errors="replace")
        if result.returncode != 1 or diagnostic not in result.stderr or output.exists():
            raise AssertionError(f"{name}: expected {diagnostic!r} with no output, got exit {result.returncode}, "
                                 f"output={output.exists()}\n{result.stderr[:1200]}")
        print(f"PASS {name}  {diagnostic}")
