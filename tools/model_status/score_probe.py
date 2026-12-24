"""Small BF16 QK transpose products. No softmax, selection, cache or model weights."""
import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"tools"))
import model_evidence as proof
import run_model_tests as runner
from run_fx_device import Scores, run_device


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build-dir", type=Path, required=True)
    cli.add_argument("--target-config", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--shape", nargs=3, type=int, required=True)
    args = cli.parse_args()
    m, k, n = args.shape
    out = args.out.resolve()
    # Exact integers preserve the independent reference and historical input bytes.
    i, j, c = torch.arange(m)[:, None], torch.arange(k), torch.arange(n)
    query = ((i * 7 + j * 3 + j // 9) % 11 - 5).bfloat16()
    j = j[:, None]
    key = ((j * 5 + c * 7 + j // 5 + c // 3) % 13 - 6).t().contiguous().bfloat16()
    actual, = run_device(Scores(), (query, key), build=args.build_dir, target=args.target_config, out=out)
    expected = (query.int() @ key.int().t()).float().numpy().tobytes()
    proof.require(actual.read_bytes() == expected, "device QK result differs from exact integer reference")
    for name, source in zip(("x.bin","w.bin"), (out/"inputs.txt").read_text(encoding="utf8").splitlines(), strict=True):
        (out/name).write_bytes(Path(source).read_bytes())
    runner.write_json(out/"summary.json", dict(shape=args.shape, exact_fp32=m*n, host_operations=0,
                                              target_hash=runner.digest(args.target_config)))


if __name__ == "__main__":
    main()
