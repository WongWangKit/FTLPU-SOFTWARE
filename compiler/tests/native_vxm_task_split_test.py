"""Exercise the NVX1 image budget at Schedule -> device-task serialization."""
import argparse
import json
from pathlib import Path
import subprocess


def frames(cycle, count):
    # Eight resident iterations consume a single command per frame.
    return (f'ftlpu.schedule.native_vxm_frames {{active_mask = 3 : i64, cycle = {cycle} : i64, '
            f'frame_interval = 128 : i64, frames = {count} : i64, global_word = 609 : i64, '
            'immediate_bits = array<i32: 1065353216, 0, 0, 0, 0, 0, 0, 0>, '
            'immediate_mask = 1 : i64, local_words = array<i32: 33, 0, 0, 0, 0, 0, 0, 0>, '
            'output_each, resident_count = 8 : i64, resident_interval = 1 : i64}')


def timeline(name, begin, end):
    return (f'ftlpu.schedule.timeline {{end = {end} : i64, name = "{name}", '
            f'start = {begin} : i64}}')


def check(args, label, first, second, expected, *, drain=True, cross_repeat=False):
    out = args.output_dir / label
    out.mkdir(parents=True, exist_ok=False)
    cut = 128 * (first + 2)
    start = cut - 4 if cross_repeat else 64
    end = cut - 3 if cross_repeat else cut - 64
    body = [frames(start, first), timeline('first', start, end)]
    if drain:
        body.append(timeline('imem.drain.first', end, cut))
    if second:
        body.extend([frames(cut + 64, second), timeline('second', cut + 64, cut + 128 * (second + 1))])
    # A physical binding keeps this a connected Schedule even without a
    # model graph. Only the native command image is being tested.
    text = """module {
  func.func @test(%arg0: tensor<4x32xf32>) attributes {ftlpu.connected_graph_schedule} {
    %0 = ftlpu.schedule.binding %arg0 {access = "input", bytes = 512 : i64, index = 0 : i64,
      name = "coeff", placement = {address_stride = 1 : i64, bank = 1 : i64, base_row = 0 : i64,
      hemisphere = "east", instruction_count = 4 : i64, kind = "fp32_quad_planar",
      slices = [0, 1, 2, 3]}, role = "activation"} : (tensor<4x32xf32>) -> tensor<4x32xf32>
    """
    (out / 'case.mlir').write_text(text + '\n    '.join(body) + '\n    return\n  }\n}\n')
    command = [args.compiler.resolve(), '--input-stage', 'schedule', '--input', 'case.mlir',
               '--target-config', args.target_config.resolve(), '--icu-compression', 'raw-macro',
               '--verify-icu-issues', '--emit-device-tasks', '--output', 'tasks.json']
    log = out / 'compile.log'
    with log.open('wb') as stream:
        result = subprocess.run(command, cwd=out, stdout=stream, stderr=subprocess.STDOUT)
    if isinstance(expected, str):
        if result.returncode == 0 or expected not in log.read_text(errors='replace'):
            raise AssertionError(f'{label} expected rejection containing {expected!r}, see {log}')
        return
    if result.returncode:
        raise RuntimeError(f'{label} failed, see {log}')
    tasks = json.loads((out / 'tasks.json').read_bytes())
    actual = [(task['schedule_start'], task['vxm_commands']) for task in tasks]
    wanted = list(zip([0, cut][:len(expected)], expected, strict=True))
    if actual != wanted:
        raise AssertionError(f'{label} serialized {actual}, expected {wanted}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', type=Path, required=True)
    parser.add_argument('--target-config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    check(args, 'exact', 2048, 2048, [4096])
    check(args, 'overflow', 2048, 2049, [2048, 2049])
    check(args, 'missing', 2048, 2049, 'no complete Plan drain', drain=False)
    check(args, 'indivisible', 4097, 0, 'indivisible VXM frame domain')
    check(args, 'repeat', 1, 4096, 'device-task cut crosses ftlpu.schedule.native_vxm_frames',
          cross_repeat=True)
