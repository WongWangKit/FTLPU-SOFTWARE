"""Check resident cleanup and rejection behavior using actual LPU32 images."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_fast_resident import Resident, check, command, outputs, verify


def run(runner, reference, out):
    cases = {k: json.loads((reference / k / "summary.json").read_bytes())
             for k in ("pair", "decode", "ragged")}
    out.mkdir(parents=True, exist_ok=False)
    replies = []
    with (out / "runner.log").open("w") as log:
        service = Resident(runner, log)

        def ask(case, mode, expected, **overrides):
            job = out / f"{len(replies)}-{case}-{mode}"
            job.mkdir()
            ref = cases[case]
            args = dict(ref["arguments"], **overrides)
            reply, _ = service.request(command(args, job, mode))
            replies.append(reply)
            check(reply, expected, str(job))
            if expected == "ERROR":
                check((job / "stats.json").exists(), False, "failed request published stats")
                return
            verify(job, mode, ref, outputs(Path(args["baseline"])))

        try:
            ask("pair", "fast", "OK fast 0")
            ask("pair", "full", "OK full 0")
            ask("ragged", "fast", "OK fast 1")
            ask("decode", "fast", "OK fast 1")
            # Missing KV after a valid Decode must never reuse its predecessor.
            ask("decode", "fast", "ERROR", kv_prefix=None)
            ask("pair", "fast", "OK fast 0")
            # This fails in report generation after a complete device execution.
            ask("pair", "fast", "ERROR", logical_macs=2**60)
            ask("pair", "full", "OK full 1")
            ask("pair", "fast", "OK fast 0")
            # Replace an input list in place. The next request must reopen it.
            inputs = out / "inputs with spaces.txt"
            inputs.write_bytes(Path(cases["pair"]["arguments"]["inputs"]).read_bytes())
            ask("pair", "fast", "OK fast 1", inputs=inputs)
            inputs.write_text(str(out / "missing.bin") + "\n", encoding="utf-8")
            ask("pair", "fast", "ERROR", inputs=inputs)
            for invalid in (["--batch"], ["--serve"], ["--sim-mode", "bogus"], []):
                check(service.request(invalid)[0], "ERROR", "malformed request")
            ask("pair", "fast", "OK fast 1")
        finally:
            service.close()
    text = (out / "runner.log").read_text(encoding="utf-8", errors="replace")
    for reason in ("cached Decode requires", "logical MACs exceed", "cannot read input"):
        if reason not in text:
            raise ValueError("missing rejection: " + reason)
    print("Resident isolation and error recovery passed", replies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    run(options.runner, options.reference, options.out)
