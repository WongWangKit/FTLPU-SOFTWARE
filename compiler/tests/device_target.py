"""Request the target's actual SXM from the stage runner, which checks its build."""
import json
from pathlib import Path


def sxm_architecture(target):
    name = json.loads(Path(target).read_bytes())["sxm"]["transpose_architecture"]
    if name not in ("fifo", "mem-buffered"):
        raise ValueError(f"unsupported runtime SXM: {name}")
    return name
