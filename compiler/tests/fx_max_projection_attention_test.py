"""Short, synthetic MAX regressions through PyTorch, the compiler and the device ABI."""
import argparse
import csv
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "compiler/tools"), str(ROOT / "tools")]
from ftlpu_frontend.block_linear import BlockLinear
from ftlpu_frontend.composites import shared_kv_attention
from run_fx_device import run_device


class SharedKV(torch.nn.Module):
    def __init__(self, heads, *, query_position=None, window=128):
        super().__init__()
        self.position = query_position
        self.window = window
        sinks = torch.tensor([-.75, .25, -.5, .5]) if heads == 4 else torch.linspace(-.75, .5, heads)
        self.register_buffer("sinks", sinks)

    def forward(self, q, kv):
        return shared_kv_attention(q, kv, self.sinks, window=self.window,
                                   query_position=self.position)


def projection(groups, k, n):
    codes = torch.randint(-3, 4, (n*groups, k), dtype=torch.int8).to(torch.float8_e4m3fn)
    scales = torch.randint(-3, 4, (groups*n//32, k//32)).float().exp2().to(torch.float8_e8m0fnu)
    layer = BlockLinear(codes, scales, 32, groups=groups)
    # Binary fractions let us check exact BF16 results. Exercise the first
    # and last elements of every physical panel, including a partial K tail.
    x = torch.zeros(8, groups, k, dtype=torch.bfloat16)
    for g in range(groups):
        x[:, g, ::320] = (g+1)*.5
        x[:, g, 319::320] = -.25
        x[:, g, -1] = .125
        x[torch.arange(8), g, torch.arange(8)*31+1] = 1
    return layer, (x.flatten(1),)


def check_wave(trace, keys, replay=False):
    required = {f"MXM.{side}{index}.Compute" for side in "EW" for index in range(2)}
    active = {unit: [] for unit in required}
    with trace.open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            unit = row["resource"]
            if unit not in required or "evidence=observed" not in row["detail"]:
                continue
            # A singleton tail may be compressed with the first beat of PV.
            if int(row["skip_first"]) or row["induction"] != "none":
                raise AssertionError(f"unsupported compute trace {row}")
            for outer in range(int(row["outer_count"])):
                for inner in range(int(row["inner_count"])):
                    delta = outer*int(row["outer_interval"]) + inner*int(row["inner_interval"])
                    active[unit].append((int(row["start"])+delta, int(row["end"])+delta))
    waves = []
    for periods in active.values():
        runs = []
        for a, b in sorted(periods):
            if runs and runs[-1][1] == a:
                runs[-1] = (runs[-1][0], b)
            else:
                runs.append((a, b))
        waves.append(runs)
    qk = [min(keys-i, 320) for i in range(0, keys, 320)]
    durations = qk * (2 if replay else 1) + [128] * len(qk)
    for unit in waves:
        if [b-a for a, b in unit] != durations:
            raise AssertionError(f"unexpected QK/PV panel sequence {unit}, expected {durations}")
    # E/W starts can differ by one hop, so a one-key QK tail may have
    # no cycle with all four MXMs computing at once. Require a full QK wave
    # and concurrent PV on every panel, including that ragged final panel.
    for panel, duration in zip(zip(*waves), durations):
        if duration > 1 and max(a for a, _ in panel) >= min(b for _, b in panel):
            raise AssertionError(f"missing four-MXM QK/PV overlap {panel}")


def check_positions(q, kv, model):
    # Position is measured in the original KV sequence, before any
    # completely masked prefix is removed during lowering.
    end = kv.shape[1] - q.shape[1]
    for position, window in ((-1, 128), (end+1, 0), (end, -1)):
        try:
            shared_kv_attention(q, kv, model.sinks, query_position=position, window=window)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid {position=} {window=}")
    y = model(q, kv)
    changed = kv.clone()
    changed[:, -1] += 1
    z = model(q, changed)
    torch.testing.assert_close(y[:, :-1], z[:, :-1], rtol=0, atol=0)
    if torch.equal(y[:, -1], z[:, -1]):
        raise AssertionError("the tail KV panel is not visible to the last query")
    if model.window:
        changed = kv.clone()
        changed[:, :end+1-model.window] += 1
        torch.testing.assert_close(model(q, changed), y, rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "target", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    flash_cases = {"flash": (32, 128), "long-flash": (321, 128),
                   "replay-flash": (641, 0), "prefix-flash": (32001, 128)}
    parser.add_argument("--case", choices=["groups", "n", "k", *flash_cases], required=True)
    args = parser.parse_args()
    torch.manual_seed(212)
    if args.case in flash_cases:
        keys, window = flash_cases[args.case]
        model = SharedKV(4, query_position=keys-32 if keys > 32 else None, window=window)
        inputs = tuple((torch.randn(1, t, h, 128)*.05).bfloat16() for t, h in ((32, 4), (keys, 1)))
        if keys > 32:
            # The last key belongs only to the last query's window. Make
            # omission of this panel visible even in a relative L2 check.
            inputs[1][:, -1] += .5
            check_positions(*inputs, model)
    else:
        model, inputs = projection(*{"groups": (2, 320, 640), "n": (1, 4096, 1024),
                                     "k": (1, 8320, 640)}[args.case])
    expected = model(*inputs).contiguous()
    result, = run_device(model, inputs, build=args.build, target=args.target,
                         out=args.out, connected=True)
    y = torch.frombuffer(bytearray(result.read_bytes()), dtype=torch.bfloat16).reshape(expected.shape)
    if args.case in flash_cases:
        first = max(0, keys-32+1-window) // 320 * 320 if window else 0
        check_wave(args.out / "runtime.pipeline.csv", keys-first, args.case == "replay-flash")
        # Match the short attention acceptance criteria in fx_model_blocks_test.
        a, b = y.flatten().double(), expected.flatten().double()
        relative_l2 = (a-b).norm()/b.norm()
        cosine = torch.nn.functional.cosine_similarity(a, b, dim=0)
        if not (relative_l2 < .01 and cosine > .9999):
            raise AssertionError(f"attention mismatch {relative_l2=} {cosine=}")
    else:
        torch.testing.assert_close(y, expected, atol=0, rtol=0)
    print(args.case, "max_abs", (y.float()-expected.float()).abs().max().item())


if __name__ == "__main__":
    main()
