"""Untimed, timed and encoded fixed ABI entry points must agree."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

from native_ffn_device_test import kernel as ffn
from native_moe_tile_test import kernel as moe


def check(args, folder, name, kernel, *flags):
    d = folder / name
    d.mkdir()
    common = ['--icu-compression', 'raw-macro', *flags]
    # The packed and radix templates require the compiled-in device profile.
    if name not in ('packed', 'csa2'):
        common.extend(['--target-config', args.target_config])
    source = d / 'kernel.mlir'
    source.write_text(kernel, encoding='utf8')

    def lower(src, stage, out):
        subprocess.run([args.opt, '--input', src, '--output', out,
                        '--pipeline', 'ftlpu-' + stage, *common], check=True)

    def compile_from(stage, path):
        out = d / (stage + '.ftlpu')
        subprocess.run([args.compile, '--input-stage', stage, '--input', path,
                        '--output', out, *common], check=True)
        return out.read_bytes()

    if name == 'packed':
        # The compiled-in E2M1/UE8M0 template is not available yet. Check
        # that every entry rejects it at the same scheduling boundary.
        stream = d / 'stream.mlir'
        lower(source, 'kernel-to-stream', stream)
        for stage, path in [('kernel',source), ('stream',stream)]:
            result = subprocess.run([args.compile, '--input-stage', stage, '--input', path,
                                     '--output', d / 'unsupported.ftlpu', *common],
                                    capture_output=True, text=True)
            assert result.returncode and 'native MXM quantization lowering' in result.stderr, result.stderr
        print('packed FP4 rejected at Schedule', flush=True)
        return
    expected = compile_from('kernel', source)
    stream, schedule, command = [d / (s + '.mlir') for s in ('stream', 'schedule', 'command')]
    lower(source, 'kernel-to-stream', stream)
    lower(stream, 'stream-to-schedule', schedule)
    text = schedule.read_text(encoding='utf8')
    assert 'ftlpu.stream.region' not in text and 'ftlpu.schedule.device_task' in text
    assert 'ftlpu.launch_calendar' in text and 'macro_domains' in text
    if name == 'ffn':
        for exe, flag, alias, diagnostic in (
                (args.compile, '--input-stage', 'verified-schedule', 'unknown input stage'),
                (args.opt, '--pipeline', 'ftlpu-verified-schedule-to-commands', 'unknown MLIR pipeline')):
            result = subprocess.run([exe, flag, alias, '--input', schedule, '--output', command, *common],
                                    capture_output=True, text=True)
            if not result.returncode or diagnostic not in result.stderr or command.exists():
                raise AssertionError(f"removed bypass {alias} was not rejected: {result.stderr}")
    lower(schedule, 'schedule-to-commands', command)
    assert 'ftlpu.command.device_task' in command.read_text(encoding='utf8')
    for stage, path in [('stream', stream), ('schedule', schedule), ('command', command)]:
        assert expected == compile_from(stage, path), (name, stage)
    bad = d / 'invalid.mlir'
    text, changed = re.subn(r'last_cycle = \d+ : i64', 'last_cycle = -1 : i64', text, count=1)
    assert changed
    bad.write_text(text, encoding='utf8')
    result = subprocess.run([args.opt, '--input', bad, '--output', d / 'invalid.commands.mlir',
                             '--pipeline', 'ftlpu-schedule-to-commands', *common],
                            capture_output=True, text=True)
    assert result.returncode and 'calendar' in result.stderr, result.stderr
    print(name, 'matched through Command, rejected invalid timing', flush=True)


def main():
    parser = argparse.ArgumentParser()
    for field in ('opt', 'compile', 'target-config'):
        parser.add_argument('--' + field, type=Path, required=True)
    parser.add_argument('--csa2', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        check(args, root, 'ffn', ffn(32, 64, 128, 64, 'i8', 'bf16', 'bf16',
                                    (0.03125, 0.0625, 0.125)),
              '--weight-bank', '1', '--ffn-schedule', 'fused', '--mxm-execution', 'ws')
        check(args, root, 'moe', moe(32, 11, 32, 5, 3))
        check(args, root, 'packed', """module {
          func.func @projection(%x:tensor<1x128xbf16>, %w:tensor<32x64xi8>, %s:tensor<32x4xf8E8M0FNU>) -> tensor<1x32xbf16> {
            %y = ftlpu.kernel.packed_fp4_projection %x, %w, %s : (tensor<1x128xbf16>, tensor<32x64xi8>, tensor<32x4xf8E8M0FNU>) -> tensor<1x32xbf16>
            return %y : tensor<1x32xbf16>
          }
        }""", '--mxm-execution', 'ws')
        if args.csa2:
            fixture = Path(__file__).parent / 'Inputs/csa2_indexer_top512.kernel.mlir'
            check(args, root, 'csa2', fixture.read_text(encoding='utf8').replace('16384', '512'))


if __name__ == '__main__':
    main()
