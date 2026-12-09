"""Verify a compiler-emitted normalization Plan and corrupt one contract at a time."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile


def corruptions(text):
    lines = text.splitlines(keepends=True)
    edges = [(i, line) for i, line in enumerate(lines) if '"ftlpu.plan.handoff"' in line]
    conv = next(line for _, line in edges if '"projection_conv_channel_order"' in line)
    row, norm = next((i, line) for i, line in edges if '"local_reduction_rows"' in line)
    source = re.compile(r'"ftlpu\.plan\.handoff"\((%[\w.]+)\)')
    ranges = list(re.finditer(r'\{[^{}]*\bbegin = (\d+) : i64[^{}]*\}', norm))
    assert len(ranges) >= 2, 'fixture needs at least two negotiated pairs of heads'
    first, second = ranges[:2]

    def replace(before, after):
        assert before in norm and before != after
        return ''.join([*lines[:row], norm.replace(before, after, 1), *lines[row + 1:]])

    yield 'nested_mem_address', replace('ports = {', 'ports = {hint = [{base_row = 1 : i64}], ')
    # Keep integer types and alignment intact. All failures must be semantic.
    yield 'channel_out_of_bounds', replace(first[0], first[0].replace(
        f'begin = {first[1]} : i64', 'begin = 1073741824 : i64'))
    yield 'overlapping_channels', replace(second[0], second[0].replace(
        f'begin = {second[1]} : i64', f'begin = {first[1]} : i64'))
    yield 'wrong_operand', replace('input = 0 : i64', 'input = 1 : i64')
    yield 'wrong_producer', replace(source.search(norm)[0], source.search(conv)[0])
    publics = [(i, line) for i, line in edges if '"inverse_logical_channel_view"' in line
               and source.search(line)[1] == source.search(norm)[1]]
    # The model fixture returns V through a high-channel view of Conv. The
    # shape regression exports the full Conv tensor and has no offset.
    def first_element(edge):
        attr = re.search(r'first_element = (\d+) : i64', edge[1])
        return int(attr[1]) if attr else -1
    public_row, public = max(publics, key=first_element)
    yield 'missing_public_output', ''.join(lines[:public_row] + lines[public_row + 1:])
    yield 'duplicate_public_output', ''.join(lines[:public_row] + [public] + lines[public_row:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('compile', 'opt', 'target-config', 'plan', 'kernel', 'output-dir'):
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = args.plan.read_text(encoding='utf-8')
    results = {'input': str(args.plan.resolve()),
               'plan_sha256': hashlib.sha256(args.plan.read_bytes()).hexdigest(),
               'kernel_sha256': hashlib.sha256(args.kernel.read_bytes()).hexdigest(),
               'opt_sha256': hashlib.sha256(args.opt.read_bytes()).hexdigest(), 'cases': {}}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        export_dir = Path(tmp)
        exported = export_dir / 'plan.mlir'
        command = [str(args.compile.resolve()), '--input-stage', 'kernel', '--emit-plan',
                   '--input', str(args.kernel.resolve()), '--target-config', str(args.target_config.resolve()),
                   '--mxm-execution', 'ws', '--output', str(exported)]
        log = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out / 'standalone_export.log').write_bytes(log.stdout)
        log.check_returncode()
        created = sorted(str(p.relative_to(export_dir)) for p in export_dir.rglob('*') if p.is_file())
        physical = [name for name in created if (name.endswith(('.bin', '.ftlpu', '.schedule.mlir'))
                    or Path(name).name == 'inputs.txt')]
        assert not physical, physical
        serialized = exported.read_bytes()
        (out / 'standalone.plan.mlir').write_bytes(serialized)
        results['standalone_export'] = {'equal_to_compiled_plan': serialized == args.plan.read_bytes(),
                                         'files_written': created, 'command': command}
    lines = source.splitlines(keepends=True)
    projection = next(i for i, line in enumerate(lines) if '"projection_conv_channel_order"' in line)
    writer = lines.pop(projection)
    norm = next(i for i, line in enumerate(lines) if '"local_reduction_rows"' in line)
    lines.insert(norm + 1, writer)
    valid = {'original', 'reordered_sibling_handoffs'}
    cases = [('original', source), ('reordered_sibling_handoffs', ''.join(lines)), *corruptions(source)]
    missing_region, count = re.subn(r'^  "ftlpu\.plan\.region".*\n', '', source, count=1, flags=re.MULTILINE)
    assert count == 1
    cases.append(('missing_kernel_region', missing_region))
    wrong_kernel, count = re.subn(r'ftlpu\.plan\.kernel_sha256 = "[0-9a-f]{64}"',
                                  'ftlpu.plan.kernel_sha256 = "' + '0'*64 + '"', source, count=1)
    assert count == 1
    cases.append(('wrong_kernel_signature', wrong_kernel))
    for name, ir in cases:
        mutated = out / (name + '.mlir')
        mutated.write_text(ir, encoding='utf-8')
        command = [str(args.opt.resolve()), '--target-config', str(args.target_config.resolve()),
                   '--input', str(mutated), '--output', str(out / (name + '.verified.mlir')),
                   '--pipeline', 'ftlpu-verify-plan']
        if name in valid or name in ('wrong_operand', 'wrong_producer',
                    'missing_public_output', 'duplicate_public_output',
                    'missing_kernel_region', 'wrong_kernel_signature'):
            command.extend(['--kernel-input', str(args.kernel.resolve())])
        run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        message = run.stdout.decode('utf-8', errors='replace')
        (out / (name + '.log')).write_text(message, encoding='utf-8')
        results['cases'][name] = {
            'exit_code': run.returncode,
            'passed': run.returncode == 0 if name in valid else run.returncode == 1,
            'command': command}
    (out / 'results.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    failed = [name for name, case in results['cases'].items() if not case['passed']]
    if not results['standalone_export']['equal_to_compiled_plan']:
        failed.append('standalone_export')
    if failed:
        raise AssertionError('unexpected verification results: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
