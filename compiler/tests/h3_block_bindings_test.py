"""Check S320 column labels against an archived, ordered CModel invocation.

Run on both the original (unfused) and column programs. Nothing is written
to the captured tensors, physical program, or launch manifest.
"""

import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import h3_block_bindings as abi
from h3_block_link import STAGES, ddr_column_extent, load, require, sha


def rejects(message, fn, *args):
    try:
        fn(*args)
    except ValueError as ex:
        require(message in str(ex), f"unexpected rejection: {ex}")
        return
    raise AssertionError(f"missing rejection: {message}")


def main(run):
    for start, n, physical in [(0, 1920, 1920), (3840, 1536, 1600),
                               (3840, 1600, 1600), (5120, 256, 320), (5120, 320, 320)]:
        require(ddr_column_extent(start, n) == physical, "view width")
    bad = [(-320, 320), (0, 0), (0, 256), (320, 321), (5119, 257),
           (5120, 255), (5120, 257), (5120, 319), (5120, 640), (5440, 320)]
    for start, n in bad:
        rejects("DDR view cuts", ddr_column_extent, start, n)
    manifest = run.parent / "launch.json"
    require((run / "identity.sha256").read_text().splitlines()[-1].split()[0] == sha(manifest), "manifest")
    logs = (run / "run.log").read_text().split("sxm_architecture=fifo")[1:]
    prior, rejected, tails, words = {}, 0, [], 0
    for name, entry, log in zip(STAGES, load(manifest)["parts"], logs, strict=True):
        require(entry["name"] == name, "package")
        base = run / name
        if name in ("res1", "res2"):
            views = entry["bindings"]
            inputs, out = abi.bindings(base / "task0" / "actual.runtime.ftlpu")
            last = [i for i, e in enumerate(views) if e["view"]["source_offset"] == 5120]
            require(len(last) == (1 if name == "res1" else 2), "missing tail")
            for i in last:
                index = views[i]["view"]["binding_index"]
                b = inputs[index]
                tails.append((b.shape[1], b.count))
                for corrupt in (replace(b, count=256), replace(b, mask=1), replace(b, stride=2),
                                replace(b, size=b.size - 2), replace(b, base=2048)):
                    with patch.object(abi, "bindings", return_value=({**inputs, index: corrupt}, out)):
                        rejects("linked matrix binding", abi.check_views, base, log, entry, prior.copy())
                    rejected += 1
                missing = deepcopy(entry)
                missing["bindings"].pop(i)
                rejects("incomplete source columns", abi.check_views, base, log, missing, prior.copy())
                extra = deepcopy(entry)
                extra["bindings"].append(views[i])
                rejects("repeated source columns", abi.check_views, base, log, extra, prior.copy())
                rejected += 2
        words += abi.check_views(base, log, entry, prior)["matched_loads"]
    require(words == 152320, "physical load coverage")
    print(f"Verified {words} loads and {tails}, rejected {len(bad)} ranges and {rejected} invalid bindings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
