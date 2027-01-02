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


def resident_labels(run, records, logs):
    """Replay the archived aliases and reject valid-sized but incorrect subviews."""
    prior, words, rejected, seen = {}, 0, 0, 0
    for package, (name, entry, segment) in enumerate(zip(STAGES, records, logs, strict=True)):
        require(entry["name"] == name, "package")
        folder = run / name
        stats = abi.check_resident_views(folder, segment, entry, prior, package)
        words += stats["matched_resident_words"]
        seen += stats["bindings"]
        if not package:
            continue
        inputs, output = abi.bindings(folder / "task0" / "actual.runtime.ftlpu")
        if "input_reuse" in entry:
            source, _ = abi.bindings(run / "msa" / "task0" / "actual.runtime.ftlpu")
            dst = entry["input_reuse"][-1]["view"]["binding_index"]
            binding = inputs[dst]
            invalid = (replace(binding, base=binding.base + 1), replace(binding, mask=1),
                       replace(binding, bank=1 - binding.bank), replace(binding, stride=2),
                       replace(binding, slices=binding.slices[::-1]))
            for bad in invalid:
                rejects("invalid retained input binding", abi.retained_input_layout,
                        source, {**inputs, dst: bad}, entry)
            missing = deepcopy(entry)
            missing["input_reuse"].pop()
            rejects("incomplete skip input", abi.retained_input_layout, source, inputs, missing)
            print(f'Verified {stats["retained_planes"]} retained rows and rejected {len(invalid) + 1} bad inputs')
        # The last row uses the real channel tail. On the final residual
        # choose the last 80-row group of each producer independently.
        for key in entry["edges"]:
            views = [e["view"] for e in entry["bindings"] if e["view"]["logical_argument"] == int(key)]
            last = max(views, key=lambda v: v["source_offset"])
            ix = last["binding_index"]
            b = inputs[ix]
            height = 80 if name == "res2" else 320
            require(last["source_offset"] // 5376 == 320 - height and
                    last["source_offset"] % 5376 + last["shape"][1] >= 5376, "missing tail")
            for corrupt in (replace(b, count=b.count - 1), replace(b, mask=0),
                            replace(b, stride=2), replace(b, size=b.size - 2)):
                rejects("invalid resident matrix view", abi.verify_resident_layout,
                        {**inputs, ix: corrupt}, output, entry, prior.copy(), package)
                rejected += 1
            for corrupt in (replace(b, base=b.base + 1), replace(b, bank=1 - b.bank),
                            replace(b, slices=b.slices[::-1])):
                rejects("SRAM identity mismatch", abi.verify_resident_layout,
                        {**inputs, ix: corrupt}, output, entry, prior.copy(), package)
                rejected += 1
            missing = deepcopy(entry)
            missing["bindings"] = [e for e in missing["bindings"] if e["view"]["binding_index"] != ix]
            rejects("incomplete resident coverage", abi.verify_resident_layout,
                    inputs, output, missing, prior.copy(), package)
            repeated = deepcopy(entry)
            repeated["bindings"].append(next(e for e in entry["bindings"] if e["view"] == last))
            rejects("duplicated logical row", abi.verify_resident_layout,
                    inputs, output, repeated, prior.copy(), package)
            rejected += 2
    require((seen, words, rejected) == (176, 119680, 54), "resident coverage")
    print(f"Verified {words} physical byte-plane rows across {seen} SRAM bindings, rejected {rejected} invalid views")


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
    launch = load(manifest)
    if launch.get("transport") == "sram":
        return resident_labels(run, launch["parts"], logs)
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
