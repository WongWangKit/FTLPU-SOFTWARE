"""Check weight port reservations across K pages and an odd N tail on MAX."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def check(args, root, width, blocks, paired, *, direct_columns=None):
    # The K panel fits on one unit but not two. A channel tail leaves
    # the sibling idle and must preserve the same program-wide SR binding.
    m, k = width, blocks * width - width // 5
    n = 4 * width + width // 2 if paired else 2 * width
    rounded = paired or direct_columns is not None
    if direct_columns is not None:
        # A single full-K sweep ends in MXM. The private final cast is
        # independent of VXM activation opcodes, also on the N tail.
        k, n = width, direct_columns
    x, w = f'tensor<{m}x{k}xbf16>', f'tensor<{k}x{n}xi8>'
    acc, out = f'tensor<{m}x{n}xf32>', f'tensor<{m}x{n}xbf16>'
    scales = ', '.join(['0.125'] * (blocks * ((n + width - 1) // width)))
    name = 'paired' if paired else 'narrow'
    kernel = root / (name + '.mlir')
    plan = root / (name + '.plan.mlir')
    hx, wh = root / 'hidden.bf16', root / (name + '.i8')
    hx.write_bytes(b'\x80\x3f' * (m * k))
    wh.write_bytes(b'\x01' * (k * n))
    inputs = json.dumps([hx.as_posix(), wh.as_posix()])
    # Also exercise a public FP32 result without a second N group.
    result = out if rounded else acc
    terminator = f'    return %0 : {acc}'
    if rounded:
        terminator = f"""    %1 = ftlpu.kernel.vector_alu %0, %0 {{ftlpu.logical_name = "round", ftlpu.logical_region = 1 : i64, immediate = 0.0 : f32, kind = "cast", reduce = false, use_immediate = true}} : ({acc}, {acc}) -> {out}
    return %1 : {out}"""
    body = f'''module {{
  func.func @decoder_layer(%x: {x}, %w: {w}) -> {result} attributes {{ftlpu.artifact_directory = {json.dumps(root.as_posix())}, ftlpu.logical_inputs = {inputs}}} {{
    %0 = "ftlpu.kernel.matmul"(%x, %w) <{{m = {m} : i64, k = {k} : i64, n = {n} : i64, rhs_scale = 1.0 : f32, unit = "MXM"}}> {{ftlpu.logical_name = "projection", ftlpu.logical_region = 0 : i64, rhs_block_scales = array<f32: {scales}>}} : ({x}, {w}) -> {acc}
{terminator}
  }}
}}
'''
    kernel.write_text(body, encoding='utf8')
    base = [args.compile, '--input-stage', 'kernel', '--input', kernel,
            '--target-config', args.target_config, '--sxm-architecture', 'fifo',
            '--mxm-execution', 'ws', '--icu-compression', 'raw-macro',
            '--require-resolved-handoffs']
    subprocess.run(base + ['--emit-plan', '--output', plan], check=True)
    text = plan.read_text(encoding='utf8')
    counts = tuple(text.count(k) for k in ('paired_w8_stripes', 'reserved_sibling_weight'))
    print(name, counts, flush=True)
    if paired and not (counts[0] >= 2 and counts[0] == counts[1]):
        raise AssertionError('K chain and tail use inconsistent weight ports')
    if not paired and counts != (0, 0):
        raise AssertionError('narrow projection must not reserve sibling ports')

    def replay(saved):
        return subprocess.run(base + ['--input-plan', saved, '--verify-icu-issues',
                                      '--emit-device-tasks', '--output', root / 'tasks.json'],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              errors='replace')

    good = replay(plan)
    if good.returncode:
        raise AssertionError((good.returncode, good.stdout[-800:]))
    tasks = json.loads((root / 'tasks.json').read_bytes())
    if not paired:
        if rounded and (len(tasks) != 1 or tasks[0]['weight_page_uses'] != 1 or
                        tasks[0]['vxm_commands'] != 0):
            raise AssertionError('direct MXM drain must perform the private BF16 cast')
        return
    if len(tasks) != 1 or tasks[0]['weight_page_uses'] != 6:
        raise AssertionError('expected six K pages in a single invocation')
    # The emitter validates each serialized iMEM against the logical issues.
    image = (root / tasks[0]['image']).read_bytes()
    if image.count(b'NMX2') != 4:
        raise AssertionError('expected four native MXM programs')
    corrupt = root / 'invalid.plan.mlir'
    flag = 'reserved_sibling_weight = true'
    mutations = [(flag, 'reserved_sibling_weight = false'),
                 (', ' + flag, ''),
                 (flag, 'paired_w8_stripes = true')]
    for old, new in mutations:
        if old not in text:
            raise AssertionError(f'missing expected Plan attribute {old}')
        corrupt.write_text(text.replace(old, new, 1), encoding='utf8')
        bad = replay(corrupt)
        if not bad.returncode or not any(s in bad.stdout for s in
                                         ('invalid saved overlap', 'inconsistent sibling weight ports')):
            raise AssertionError((old, new, bad.stdout[-800:]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--compile', required=True)
    parser.add_argument('--target-config', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.target_config).read_text(encoding='utf-8-sig'))
    topology = config['topology']
    width = topology['tiles_per_slice'] * topology['lanes_per_tile']
    blocks = 3 * (config['mem']['rows_per_bank'] // width) - 1
    with tempfile.TemporaryDirectory() as tmp:
        for mode in (True, False):
            root = Path(tmp) / ('paired' if mode else 'narrow')
            root.mkdir()
            check(args, root, width, blocks, mode)
        for columns in (width // 2, width, 2 * width):
            root = Path(tmp) / f'direct-{columns}'
            root.mkdir()
            check(args, root, width, 1, False, direct_columns=columns)
