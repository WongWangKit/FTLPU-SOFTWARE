"""BF16 convolution on the single-MXM, 16-slice MINI using Command MLIR."""

from pathlib import Path
import json
import math
import re
import subprocess

import numpy as np
import torch
import torch.nn.functional as F


def operation(kind, **attrs):
    def value(x):
        if isinstance(x, bool):
            return str(x).lower()
        if isinstance(x, int):
            return f"{x} : i64"
        if isinstance(x, dict):
            return "{" + ", ".join(f"{k} = {value(v)}" for k, v in x.items()) + "}"
        return json.dumps(x)

    fields = ", ".join(f"{k} = {value(v)}" for k, v in attrs.items())
    return f"    ftlpu.command.{kind} {{{fields}}}"


def kernel(positions, k_tiles, n_tiles):
    # Each SRAM row holds eight bytes. Bank 0 supplies 16 weight byte
    # streams. Bank 1 supplies two activation streams and receives four FP32 planes.
    lines = ["module {", "  func.func @main() {"]

    def binding(index, name, role, rows, sl, bank):
        lines.append(
            operation(
                "binding",
                access="output" if role == "result" else "input",
                index=index,
                name=name,
                role=role,
                shape=[rows, 8],
                bytes=rows * 8,
                element_type="i8",
                ready_cycle=0,
                initializer="none",
                initializer_config={},
                placement=dict(
                    kind="vector",
                    hemisphere="east",
                    bank=bank,
                    slices=[sl],
                    base_row=0,
                    address_stride=1,
                    instruction_count=rows,
                ),
            )
        )

    for sl in range(16):
        binding(sl, f"weights{sl}", "weight", k_tiles * n_tiles, sl, 0)
    for plane in range(2):
        binding(
            16 + plane, f"input{plane}", "activation", k_tiles * positions, plane, 1
        )
    for plane in range(4):
        binding(plane, f"result{plane}", "result", n_tiles * positions, 4 + plane, 1)

    def mem(sl, bank, when, address, stream, count, write=False):
        # Both forward MEM outputs and reverse MEM inputs use boundary group+1.
        latency = 6 - sl // 4
        lines.append(
            operation(
                "mem",
                cycle=when + (latency if write else -latency),
                queue=sl * 2 + bank,
                opcode="write" if write else "read",
                address=address,
                packed_stream=stream,
                repeat_count=count,
                repeat_interval=1,
                address_stride=1,
            )
        )

    def mxm(opcode, cycle, rows=1, address=0, emit=False):
        lines.append(
            operation(
                "mxm",
                opcode=opcode,
                queue=0,
                cycle=cycle,
                weight_buffer=0,
                weight_column=0,
                activation_stream_base=16,
                output_stream_base=0,
                repeat_count=rows,
                repeat_interval=1,
                accumulator_address=address,
                accumulator_row_stride=1,
                accumulator_clear=emit,
                accumulator_destination="stream" if emit else "sram",
                data_format="bf16",
            )
        )

    cycle = 12
    for n in range(n_tiles):
        for start in range(0, positions, 32):  # 32 FP32 accumulator rows on MINI
            count = min(32, positions - start)
            for k in range(k_tiles):
                for sl in range(16):
                    mem(sl, 0, cycle, n * k_tiles + k, sl, 1)
                mxm("iw", cycle)
                compute = cycle + 3
                for plane in range(2):
                    mem(plane, 1, compute, k * positions + start, 16 + plane, count)
                last = k + 1 == k_tiles
                for row in range(0, count, 8):
                    mxm("compute", compute + row, min(8, count - row), row, last)
                if last:
                    for plane in range(4):
                        mem(
                            4 + plane,
                            1,
                            compute,
                            n * positions + start,
                            32 + plane,
                            count,
                            True,
                        )
                cycle = compute + count + 6
    return "\n".join([*lines, "    return", "  }", "}", ""])


def bf16_words(t):
    return (
        t.detach()
        .cpu()
        .contiguous()
        .to(torch.bfloat16)
        .view(torch.int16)
        .numpy()
        .view(np.uint16)
    )


class MiniConvolutions:
    def __init__(self, compiler, runner, target, directory):
        self.compiler, self.runner, self.target = compiler, runner, target
        self.directory = Path(directory)
        self.programs = {}
        self.calls = 0
        self.cycles = 0
        cfg = json.loads(Path(target).read_text())
        if (
            cfg["target"]["name"] != "ftlpu-lpu-mini"
            or cfg["mem"]["slices_per_hemisphere"] != 16
            or cfg["mem"]["banks_per_slice"] != 2
            or cfg["mem"]["rows_per_bank"] != 16384
        ):
            raise ValueError("expected the 16-slice LPU-MINI target")

    def program(self, m, k, n):
        key = (m, k, n)
        if key not in self.programs:
            folder = self.directory / "kernels"
            folder.mkdir(parents=True, exist_ok=True)
            stem = folder / f"gemm_{m}x{k*8}x{n*8}"
            ir, image = stem.with_suffix(".mlir"), stem.with_suffix(".ftlpu")
            ir.write_text(kernel(m, k, n))
            subprocess.run(
                [
                    self.compiler,
                    "--input",
                    ir,
                    "--input-stage",
                    "command",
                    "--target-config",
                    self.target,
                    "--output",
                    image,
                ],
                check=True,
            )
            self.programs[key] = image
        return self.programs[key]

    def __call__(self, layer, x):
        if x.shape[0] != 1 or layer.groups != 1 or layer.padding_mode != "zeros":
            raise ValueError(
                "the SelfSVD fixture uses single-frame, ungrouped zero-padded convolution"
            )
        patches = F.unfold(
            x,
            layer.kernel_size,
            dilation=layer.dilation,
            padding=layer.padding,
            stride=layer.stride,
        )[0].T
        weight = layer.weight.flatten(1)
        m, k = patches.shape
        n = weight.shape[0]
        kt, nt = math.ceil(k / 8), math.ceil(n / 8)
        # Pad the K and output-channel tails. Within a weight row the eight
        # lanes correspond to K, and the slice pair selects an output channel.
        w = bf16_words(F.pad(weight, (0, kt * 8 - k, 0, nt * 8 - n)))
        w = w.reshape(nt, 8, kt, 8).transpose(0, 2, 1, 3)
        folder = self.directory / "io"
        folder.mkdir(parents=True, exist_ok=True)
        paths = [folder / f"input{i}.bin" for i in range(18)]
        for ch in range(8):
            for b in range(2):
                (w[:, :, ch, :] >> (8 * b)).astype("u1").tofile(paths[ch * 2 + b])
        listing = folder / "inputs.txt"
        listing.write_text("".join(str(p.resolve()) + "\n" for p in paths))
        result = np.empty((m, n), dtype=np.float32)
        max_rows = min(256, (16384 // max(kt, nt)) // 8 * 8)
        if not max_rows or kt * nt > 16384:
            raise ValueError("convolution exceeds MINI staging banks")
        for first in range(0, m, max_rows):
            part = patches[first : first + max_rows]
            rows = len(part)
            a = (
                bf16_words(F.pad(part, (0, kt * 8 - k)))
                .reshape(rows, kt, 8)
                .transpose(1, 0, 2)
            )
            for b in range(2):
                (a >> (8 * b)).astype("u1").tofile(paths[16 + b])
            completed = subprocess.run(
                [self.runner, self.program(rows, kt, nt), listing, folder / "result"],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            )
            self.cycles += int(re.search(r"cycles=(\d+)", completed.stdout).group(1))
            planes = [
                np.fromfile(folder / f"result.{b}.bin", "u1").reshape(nt, rows, 8)
                for b in range(4)
            ]
            fp32 = np.stack(planes, axis=-1).copy().view("<f4").reshape(nt, rows, 8)
            result[first : first + rows] = fp32.transpose(1, 0, 2).reshape(
                rows, nt * 8
            )[:, :n]
        self.calls += 1
        h, w = [
            (d + 2 * p - di * (s - 1) - 1) // st + 1
            for d, p, di, s, st in zip(
                x.shape[2:],
                layer.padding,
                layer.dilation,
                layer.kernel_size,
                layer.stride,
            )
        ]
        y = torch.from_numpy(result.T.copy()).reshape(1, n, h, w)
        return y if layer.bias is None else y + layer.bias.reshape(1, n, 1, 1)
