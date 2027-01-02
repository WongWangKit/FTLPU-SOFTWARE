"""MAX FIFO compiler regression for a short, projected multi-head rotary input."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import tempfile


def write_kernel(root, m=8, k=5376, heads=11, width=128):
    # Two K pages, more than one N band, a short final column block, and
    # heads spanning two 320-lane words. Values only exercise packaging.
    n = heads * width
    files = [root / name for name in ('positions.f32', 'x.bf16', 'rhs.i8', 'gain.f32')]
    files[0].write_bytes(bytes(12 * m))
    files[1].write_bytes(b'\x80\x3f' * (m * k))
    files[2].write_bytes(b'\x01' * (k * n))
    files[3].write_bytes(b'\x00\x00\x80\x3f' * width)
    inputs = json.dumps([p.as_posix() for p in files])
    groups = (k + 319) // 320
    blocks = (n + 319) // 320
    scales = ', '.join(['0.125'] * (groups * blocks))
    x, w = f'tensor<{m}x{k}xbf16>', f'tensor<{k}x{n}xi8>'
    positions, gain = f'tensor<{m}x3xf32>', f'tensor<{width}xf32>'
    acc, rounded = f'tensor<{m}x{n}xf32>', f'tensor<{m}x{n}xbf16>'
    rows = f'tensor<{m * heads}x{width}xbf16>'
    norm = f'tensor<{m * heads}x{width}xf32>'
    view = f'tensor<{m}x{heads}x{width}xf32>'
    out = f'tensor<{m}x{heads}x{width}xbf16>'
    body = f"""module {{
  func.func @decoder_layer(%p: {positions}, %x: {x}, %w: {w}, %g: {gain}) -> {out}
      attributes {{ftlpu.artifact_directory = "{root.as_posix()}", ftlpu.logical_inputs = {inputs}}} {{
    %0 = "ftlpu.kernel.matmul"(%x, %w) <{{m = {m} : i64, k = {k} : i64, n = {n} : i64, rhs_scale = 1.0 : f32, unit = "MXM"}}> {{ftlpu.logical_name = "proj", ftlpu.logical_region = 0 : i64, rhs_block_scales = array<f32: {scales}>}} : ({x}, {w}) -> {acc}
    %1 = ftlpu.kernel.vector_alu %0, %0 {{ftlpu.logical_name = "round", ftlpu.logical_region = 1 : i64, immediate = 0.0 : f32, kind = "cast", reduce = false, use_immediate = true}} : ({acc}, {acc}) -> {rounded}
    %2 = ftlpu.kernel.reshape %1 {{ftlpu.logical_name = "rows", ftlpu.logical_region = 2 : i64}} : ({rounded}) -> {rows}
    %3 = ftlpu.kernel.rms_norm %2, %g {{axis = -1 : i64, epsilon = 1.0e-5 : f32, ftlpu.logical_name = "norm", ftlpu.logical_region = 3 : i64}} : ({rows}, {gain}) -> {norm}
    %4 = ftlpu.kernel.reshape %3 {{ftlpu.logical_name = "heads", ftlpu.logical_region = 4 : i64}} : ({norm}) -> {view}
    %5 = ftlpu.kernel.multi_axis_rope %4, %p {{frequencies_per_axis = 16 : i64, ftlpu.logical_name = "rotary", ftlpu.logical_region = 5 : i64, theta = 10000.0 : f32}} : ({view}, {positions}) -> {out}
    return %5 : {out}
  }}
}}
"""
    (root / 'kernel.mlir').write_text(body, encoding='utf8')
    return groups, blocks


def check(args, root):
    groups, blocks = write_kernel(root)
    base = [args.compile.resolve(), '--input-stage', 'kernel', '--input', 'kernel.mlir',
            '--target-config', args.target_config.resolve(), '--sxm-architecture', 'fifo',
            '--mxm-execution', 'ws', '--icu-compression', 'raw-macro', '--require-resolved-handoffs']
    subprocess.run([*base, '--emit-plan', '--output', 'plan.mlir'], cwd=root, check=True)
    plan = (root / 'plan.mlir').read_text(encoding='utf8')
    if 'paired_sum' in plan or 'acc_reduction' not in plan or 'gather_serial_vector_operand' not in plan:
        raise AssertionError('missing ACC continuity or split-head gathers')

    def replay(name):
        return subprocess.run([*base, '--input-plan', name, '--emit-device-tasks',
                               '--verify-icu-issues', '--output', 'tasks.json'], cwd=root,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    valid = replay('plan.mlir')
    if valid.returncode:
        raise AssertionError(valid.stdout[-800:])
    schedule = (root / 'decoder_layer.schedule.mlir').read_text(encoding='utf8')
    if 'ftlpu.schedule.vxm ' in schedule or 'ftlpu.schedule.native_vxm_frames ' not in schedule:
        raise AssertionError('expected only native VXM frames')
    by_unit = defaultdict(list)
    for line in schedule.splitlines():
        if 'ftlpu.schedule.native_w8_tile ' in line:
            fields = dict(re.findall(r'(\w+) = "?([\w]+)', line))
            by_unit[fields['unit_id']].append(fields)
    expected = ['store'] + ['acc_store'] * (groups - 2) + ['acc_out']
    chains = 0
    for tiles in by_unit.values():
        tiles.sort(key=lambda f: int(f['cycle']))
        for start in range(0, len(tiles), groups):
            chain = tiles[start:start + groups]
            if ([f['backend'] for f in chain] != expected or
                    len({f['accumulator_row'] for f in chain}) != 1 or
                    [f['bf16_output'] for f in chain] != ['false'] * (groups - 1) + ['true']):
                raise AssertionError('interrupted accumulator or early BF16 rounding')
            chains += 1
    if chains != blocks:
        raise AssertionError((chains, blocks))
    boundary = re.search(r'first_k = ([1-9]\d*) : i64', plan)
    if not boundary:
        raise AssertionError('expected more than one K page')
    for before, after, diagnostic in [
            ('read_fifo_east_words', 'read_fifo_west_words', 'invalid saved tile operand'),
            (boundary[0], 'first_k = 1 : i64', 'invalid saved overlap')]:
        if before not in plan:
            raise AssertionError(before)
        (root / 'bad.mlir').write_text(plan.replace(before, after, 1), encoding='utf8')
        bad = replay('bad.mlir')
        if bad.returncode != 1 or diagnostic not in bad.stdout:
            raise AssertionError((before, bad.stdout[-800:]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile', required=True, type=Path)
    parser.add_argument('--target-config', required=True, type=Path)
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args(), Path(tmp).resolve())
