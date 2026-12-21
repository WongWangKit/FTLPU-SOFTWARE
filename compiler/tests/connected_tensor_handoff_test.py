"""Check the paired Kernel-to-Tensor and scheduling passes on a frozen connected graph.

The case directory contains kernel.mlir with absolute logical input paths,
plan.mlir, graph_plan.json, tasks.json, model.ftlpum, tasks and inputs.txt.
A fresh output directory keeps all diagnostic files away from the baseline.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs(folder):
    return [digest(folder / x) for x in (folder / 'inputs.txt').read_text().splitlines()]


def check_disk_replay(opt, config, base, out, env, legacy):
    """The separate opt invocations cannot share a placement proof."""
    cmd = [str(opt.resolve()), '--target-config', str(config.resolve()),
           '--sxm-architecture', 'fifo', '--mxm-execution', 'ws']

    def run(stage, source, dest, *extra, reject=None):
        log = out / (dest + '.log')
        with log.open('wb') as stream:
            result = subprocess.run([*cmd, '--pipeline', stage, '--input', str(source),
                                     '--output', dest, *extra], cwd=out, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        if reject:
            if (result.returncode != 1 or (out / dest).exists() or
                    reject not in log.read_bytes()):
                raise ValueError(f'expected an allocation rejection, see {log}')
        elif result.returncode:
            raise ValueError(f'{stage} failed, see {log}')

    run('ftlpu-plan-to-tensor', base / 'plan.mlir', 'tensor.mlir', '--kernel-input', 'kernel.mlir')
    run('ftlpu-tensor-to-schedule', 'tensor.mlir', 'replay.mlir')
    run('ftlpu-kernel-to-schedule', 'kernel.mlir', 'paired.mlir')

    def schedule(filename):
        return [s.strip() for s in (out / filename).read_text(encoding='utf-8').splitlines()
                if 'ftlpu.schedule.' in s]

    timed = schedule('paired.mlir')
    if not timed or timed != schedule('replay.mlir'):
        raise ValueError('separate Tensor replay changed the Schedule operations')
    text = (out / 'tensor.mlir').read_text(encoding='utf-8')
    if legacy:
        run('ftlpu-tensor-to-schedule', legacy.resolve(), 'legacy.mlir')
        if timed != schedule('legacy.mlir'):
            raise ValueError('legacy Tensor replay changed the Schedule operations')
    prefix = 'ftlpu.bound_output_allocations = ['
    offset = text.index(prefix) + len(prefix)
    end = text.index(']', offset)
    records = text[offset:end]
    invalid = b'invalid bound Tensor output allocation'
    tests = {
        'base': (r'base_row = (\d+) : i64', lambda m: f'base_row = {int(m[1])+1} : i64'),
        'width': (r'base_row = \d+ : i64', 'base_row = 0 : i128'),
        'pairs': (r'slice_pairs = \d+ : i64', 'slice_pairs = 999 : i64'),
        'rows': (r'reserved_rows = \d+ : i64', 'reserved_rows = -1 : i64'),
        'requested': (r'requested_rows = \d+ : i64', 'requested_rows = -1 : i64'),
        'lifetime': (r'lifetime = array<i64:[^>]*>', 'lifetime = array<i64: 3, 3>'),
        'access': (r'queue_accesses = array<i64[^>]*>', 'queue_accesses = array<i64: -1, 0>'),
        'reserve': (r'reserve_queue = (true|false)',
                    lambda m: 'reserve_queue = ' + ('false' if m[1] == 'true' else 'true')),
    }
    for key, (pattern, replacement) in tests.items():
        bad, count = re.subn(pattern, replacement, records, count=1)
        if not count or records == bad:
            raise ValueError(f'test requires a concrete output allocation with {key}')
        (out / 'mutated.mlir').write_text(text[:offset] + bad + text[end:], encoding='utf-8')
        run('ftlpu-tensor-to-schedule', 'mutated.mlir', key + '-rejected.mlir', reject=invalid)
    rejected = list(tests)
    # Also try a valid positive size that omits the reserved second half.
    for match in re.finditer(r'requested_rows = (\d+) : i64, reserve_queue = true, '
                             r'reserved_rows = (\d+) : i64', records):
        if int(match[2]) > int(match[1]):
            bad = records[:match.start(2)] + match[1] + records[match.end(2):]
            (out / 'mutated.mlir').write_text(text[:offset] + bad + text[end:], encoding='utf-8')
            run('ftlpu-tensor-to-schedule', 'mutated.mlir', 'short-rejected.mlir', reject=invalid)
            rejected.append('underclaim')
            break
    first, sep, rest = records.partition('}, {')
    if sep:
        first, rest = first + '}', '{' + rest
        for name, bad, reason in [
                ('extra', records + ', ' + first, b'unused bound Tensor output allocations'),
                ('missing', rest, invalid), ('order', rest + ', ' + first, invalid)]:
            (out / 'mutated.mlir').write_text(text[:offset] + bad + text[end:], encoding='utf-8')
            run('ftlpu-tensor-to-schedule', 'mutated.mlir', name + '-rejected.mlir', reject=reason)
            rejected.append(name)
    key = 'ftlpu.bound_memory_version = 1 : i64'
    if key not in text:
        raise ValueError('missing output allocation version')
    (out / 'mutated.mlir').write_text(text.replace(key, key.replace('1 :', '2 :'), 1),
                                      encoding='utf-8')
    run('ftlpu-tensor-to-schedule', 'mutated.mlir', 'version-rejected.mlir',
        reject=b'unsupported bound Tensor memory version')
    return len(timed), [*rejected, 'version']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('compile', 'case', 'target-config', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--fresh-plan', action='store_true')
    p.add_argument('--opt', type=Path, help='also test separate Tensor replay on a connected crop')
    p.add_argument('--legacy-tensor', type=Path, help='pre-versioned Tensor for the same graph')
    args = p.parse_args()
    if args.legacy_tensor and not args.opt:
        p.error('--legacy-tensor requires --opt')
    base, out = args.case.resolve(), args.out.resolve()
    kernel = (base / 'kernel.mlir').read_text(encoding='utf-8')
    kernel, count = re.subn(r'ftlpu\.artifact_directory = "[^"]*"',
                            lambda _: f'ftlpu.artifact_directory = "{out.as_posix()}"', kernel)
    if count != 1:
        raise ValueError('expected one connected graph artifact directory')
    out.mkdir(parents=True)
    (out / 'kernel.mlir').write_text(kernel, encoding='utf-8')
    cmd = [str(args.compile.resolve()), '--input-stage', 'kernel', '--input', 'kernel.mlir',
           '--target-config', str(args.target_config.resolve()), '--icu-compression', 'raw-macro',
           '--sxm-architecture', 'fifo', '--mxm-execution', 'ws', '--require-resolved-handoffs',
           '--emit-device-tasks', '--verify-icu-issues', '--device-task-inputs', 'inputs.txt',
           '--output', 'tasks.json']
    if not args.fresh_plan:
        cmd.extend(['--input-plan', str(base / 'plan.mlir')])
    env = {k: v for k, v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_GRAPH_PROGRESS='1', TMP=str(out), TEMP=str(out))
    start = time.perf_counter()
    with (out / 'compile.log').open('wb') as log:
        subprocess.run(cmd, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = time.perf_counter() - start
    if (out / 'compile.log').read_bytes().count(b'scheduling verified Tensor without replanning') != 1:
        raise ValueError('connected pipeline did not consume exactly one placement proof')
    files = ['tasks.json', 'model.ftlpum', 'graph_plan.json']
    files.extend(t['image'] for t in json.loads((base / 'tasks.json').read_bytes()))
    same = {name: digest(base / name) == digest(out / name) for name in files}
    same['inputs'] = inputs(base) == inputs(out)
    report = dict(command=cmd, compiler=digest(args.compile), seconds=elapsed, same=same)
    if args.opt:
        report['replayed_ops'], report['rejected'] = check_disk_replay(
            args.opt, args.target_config, base, out, env, args.legacy_tensor)
        if args.legacy_tensor:
            report['legacy_tensor'] = digest(args.legacy_tensor)
    (out / 'check.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(base.name, round(elapsed, 3), same, flush=True)
    if not all(same.values()):
        raise ValueError('physical graph or device program changed')


if __name__ == '__main__':
    main()
