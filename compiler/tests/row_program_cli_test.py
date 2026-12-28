"""Exercise the row-program CLI's rejection path using a bound Kernel."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def verify(compiler, kernel, target, unrelated):
    cases = [
        ("scope", unrelated, ["--emit-row-program"], "expected a stateless packed gated projection"),
        ("bandwidth", kernel, ["--emit-row-program", "--row-bandwidth-mbps", "2147483647"],
         "bandwidth exceeds physical peak"),
        ("output", kernel, ["--emit-row-program", "--emit-plan"],
         "without other output modes"),
        ("negative", kernel, ["--emit-row-program", "--row-tile-trials", "-1"],
         "expected 1..64 row tile trials"),
        ("overflow", kernel, ["--emit-row-program", "--row-tile-trials", "65"],
         "expected 1..64 row tile trials"),
        ("detached", kernel, ["--row-tile-trials", "2"],
         "row tile options require --emit-row-program"),
        ("policy_without_program", kernel, ["--row-allow-net-regression"],
         "row tile options require --emit-row-program"),
        ("ingress", kernel, ["--emit-row-program", "--row-ingress-mbps", "0"],
         "expected positive end-to-end physical I/O MB/s"),
        ("egress", kernel, ["--emit-row-program", "--row-egress-mbps", "-1"],
         "expected positive end-to-end physical I/O MB/s"),
        ("ingress_too_fast", kernel, ["--emit-row-program", "--row-ingress-mbps", "2147483647"],
         "bandwidth exceeds physical peak"),
        ("egress_too_fast", kernel, ["--emit-row-program", "--row-egress-mbps", "2147483647"],
         "bandwidth exceeds physical peak"),
    ]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, source, options, expected in cases:
            output = Path(tmp) / (name + ".json")
            run = subprocess.run([compiler, "--input-stage", "kernel", "--input", source,
                                  "--target-config", target, "--output", output, *options],
                                 capture_output=True)
            diagnostic = run.stderr.decode("utf-8", "replace")
            if (run.returncode != 1 or expected not in diagnostic or output.exists()
                    or output.with_suffix(".json.d").exists()):
                raise RuntimeError(f"{name} returned {run.returncode} with {diagnostic[:400]}")
            results.append(dict(case=name, rc=run.returncode, message=diagnostic.strip()))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compile", required=True, type=Path)
    p.add_argument("--kernel", required=True, type=Path)
    p.add_argument("--target-config", required=True, type=Path)
    p.add_argument("--unrelated", required=True, type=Path,
                   help="A valid Kernel outside the supported graph contract")
    args = p.parse_args()
    print(json.dumps(verify(args.compile, args.kernel, args.target_config, args.unrelated), indent=2))
