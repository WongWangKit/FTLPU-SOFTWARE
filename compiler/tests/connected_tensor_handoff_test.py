"""Check compilation and independent Stream replay on a frozen connected graph.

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

from device_target import sxm_architecture


def sxm_args(config):
    # The explicit compiler flag only names FIFO. MEM buffering is selected
    # by the hardware JSON and checked against the tool's physical target.
    return ['--sxm-architecture', 'fifo'] if sxm_architecture(config) == 'fifo' else []


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs(folder):
    return [digest(folder / x) for x in (folder / 'inputs.txt').read_text().splitlines()]


def check_disk_replay(opt, config, plan, out, env, legacy_tensor, legacy_stream, logical_inputs=None,
                      resident_interface=None):
    """Each transition runs in a new process. Only allocation sees the Kernel."""
    cmd = [str(opt.resolve()), '--target-config', str(config.resolve()),
           *sxm_args(config), '--mxm-execution', 'ws',
           '--icu-compression', 'raw-macro']
    commands = []

    def run(stage, source, dest, *extra, reject=None):
        log = out / (dest + '.log')
        args = [*cmd, '--pipeline', stage, '--input', str(source), '--output', dest, *extra]
        with log.open('wb') as stream:
            result = subprocess.run(args, cwd=out, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        commands.append(dict(argv=args, exit=result.returncode))
        if reject:
            if (result.returncode != 1 or (out / dest).exists() or
                    reject not in log.read_bytes()):
                raise ValueError(f'expected a binding rejection, see {log}')
        elif result.returncode:
            raise ValueError(f'{stage} failed, see {log}')

    def schedule(filename):
        with (out / filename).open(encoding='utf-8') as f:
            return [line.strip() for line in f if 'ftlpu.schedule.' in line]

    binding = ['--logical-input-list', str(logical_inputs)] if logical_inputs else []
    if resident_interface:
        binding.extend(['--resident-interface', str(resident_interface.resolve())])
    # A broadcast input must reserve one word per element on both byte planes.
    # Corrupt only the saved Plan in this negative test, never the Kernel.
    text = plan.read_text(encoding='utf-8')
    scalar = re.search(r'c2c_ingress = \{[^}]*layout = "fp16_scalar_broadcast_planar", '
                       r'rows_per_group = ([0-9]+) : i64', text)
    if scalar:
        bad = out / 'wrong-scalar-extent.mlir'
        bad.write_text(text[:scalar.start(1)] + str(int(scalar[1])+1) + text[scalar.end(1):],
                       encoding='utf-8')
        run('ftlpu-plan-to-tensor', bad, 'rejected-scalar.mlir', '--kernel-input', 'kernel.mlir',
            *binding, reject=b'scalar BF16 ingress requires one physical word per logical element')
    run('ftlpu-plan-to-tensor', plan, 'tensor.mlir', '--kernel-input', 'kernel.mlir', *binding)
    if resident_interface and b'ftlpu.resident_interface' in (out / 'tensor.mlir').read_bytes():
        raise ValueError('bound Tensor retained a peer path')
    run('ftlpu-tensor-to-schedule', 'tensor.mlir', 'paired.mlir')
    timed = schedule('paired.mlir')
    graph = out / 'graph_plan.json'
    physical = digest(graph)
    graph.rename(out / 'paired.graph_plan.json')
    if not timed:
        raise ValueError('empty connected schedule')

    def replay(source, name):
        run('ftlpu-stream-to-schedule', source, name)
        if timed != schedule(name) or physical != digest(graph):
            raise ValueError(f'independent replay changed schedule or physical graph in {name}')
        graph.rename(out / (name + '.graph_plan.json'))

    run('ftlpu-tensor-to-stream', 'tensor.mlir', 'stream.mlir')
    run('ftlpu-verify-stream', 'stream.mlir', 'verified.mlir')
    text = (out / 'stream.mlir').read_text(encoding='utf-8')
    if ('ftlpu.stream_graph' not in text or 'ftlpu.stream.region' not in text or
            'ftlpu.physical_graph' not in text or 'ftlpu.logical_inputs =' in text or
            'ftlpu.schedule.' in text or 'ftlpu.tensor.bound_tile' in text):
        raise ValueError('expected an untimed, self-contained physical Stream')
    replay('stream.mlir', 'replay.mlir')
    if legacy_tensor:
        run('ftlpu-tensor-to-stream', legacy_tensor.resolve(), 'legacy-stream.mlir')
        replay('legacy-stream.mlir', 'legacy-schedule.mlir')
    if legacy_stream:
        replay(legacy_stream.resolve(), 'old-stream-schedule.mlir')

    rejected = []

    def reject(name, pattern, replacement, diagnostic, stage='ftlpu-stream-to-schedule'):
        bad, count = re.subn(pattern, replacement, text, count=1)
        if not count or bad == text:
            raise ValueError(f'fixture needs a Stream binding for {name}')
        (out / 'mutated.mlir').write_text(bad, encoding='utf-8')
        run(stage, 'mutated.mlir', name + '-rejected.mlir', reject=diagnostic)
        rejected.append(name)

    reject('row', r'(ftlpu\.bound_output_allocations = \[[^\]]*?base_row = )\d+',
           r'\g<1>-1', b'invalid bound Tensor output allocation')
    reject('placement', r'(output_ports = \[\{[^}]*?base_row = )(\d+) : i64',
           lambda m: f'{m[1]}{int(m[2]) + 1} : i64',
           b'physical Tensor port or dependency mismatch')
    reject('destination', r'target_port = \d+ : i64', 'target_port = -1 : i64',
           b'invalid Stream destination port', 'ftlpu-verify-stream')
    reject('delivery', r'delivery = "(?:resident|ingress|transfer)"', 'delivery = "unknown"',
           b'invalid Stream delivery', 'ftlpu-verify-stream')
    reject('export', r'requires_gather = (true|false)',
           lambda m: 'requires_gather = ' + ('false' if m[1] == 'true' else 'true'),
           b'physical Tensor output disagrees')
    reject('graph', r'ftlpu\.physical_graph = ', 'ftlpu.omitted_graph = ',
           b'missing physical graph', 'ftlpu-verify-stream')
    return dict(replayed_ops=len(timed), rejected=rejected, commands=commands,
                stream=digest(out / 'stream.mlir'), physical_graph=physical,
                opt=digest(opt))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('compile', 'case', 'target-config', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--fresh-plan', action='store_true')
    kernel_source = p.add_mutually_exclusive_group()
    kernel_source.add_argument('--export', type=Path, help='PyTorch export with model.kernel.mlir and logical_inputs.txt')
    kernel_source.add_argument('--bound-kernel', type=Path, help='Kernel with embedded logical input file names')
    p.add_argument('--resident-interface', type=Path, help='Physical constraints for the column interfaces')
    p.add_argument('--split-affine-rows', action='store_true', help='Choose quarter rows when creating a new Plan')
    p.add_argument('--opt', type=Path, help='also test independent physical Stream replay')
    p.add_argument('--legacy-tensor', type=Path, help='earlier physical Tensor with a Stream graph payload')
    p.add_argument('--legacy-stream', type=Path, help='earlier Stream for the same graph')
    args = p.parse_args()
    if (args.legacy_tensor or args.legacy_stream) and not args.opt:
        p.error('legacy file checks require --opt')
    base, out = args.case.resolve(), args.out.resolve()
    logical_inputs = None
    if args.split_affine_rows and not (args.resident_interface and args.fresh_plan):
        p.error('--split-affine-rows requires --resident-interface and --fresh-plan')
    if args.bound_kernel:
        kernel = args.bound_kernel.read_text(encoding='utf-8')
    elif args.export:
        logical_inputs = (args.export / 'logical_inputs.txt').resolve(strict=True)
        kernel = (args.export / 'model.kernel.mlir').read_text(encoding='utf-8')
    else:
        kernel = (base / 'kernel.mlir').read_text(encoding='utf-8')
        kernel, count = re.subn(r'ftlpu\.artifact_directory = "[^"]*"',
                                lambda _: f'ftlpu.artifact_directory = "{out.as_posix()}"', kernel)
        if count != 1:
            raise ValueError('expected one connected graph artifact directory')
    out.mkdir(parents=True)
    (out / 'kernel.mlir').write_text(kernel, encoding='utf-8')
    cmd = [str(args.compile.resolve()), '--input-stage', 'kernel', '--input', 'kernel.mlir',
           '--target-config', str(args.target_config.resolve()), '--icu-compression', 'raw-macro',
           *sxm_args(args.target_config), '--mxm-execution', 'ws', '--require-resolved-handoffs',
           '--emit-device-tasks', '--verify-icu-issues', '--device-task-inputs', 'inputs.txt',
           '--output', 'tasks.json']
    if logical_inputs:
        cmd.extend(['--logical-inputs', str(logical_inputs)])
    creating = None
    plan = (out if args.fresh_plan else base) / 'plan.mlir'
    if args.resident_interface:
        # Only physical binding reads adjacent programs. Emit a fresh Plan
        # separately to ensure none of its decisions need the interface.
        if args.fresh_plan:
            creating = cmd[:cmd.index('--emit-device-tasks')] + ['--emit-plan', '--output', 'plan.mlir']
            if logical_inputs:
                creating.extend(['--logical-inputs', str(logical_inputs)])
            if args.split_affine_rows:
                creating.append('--split-affine-rows')
        cmd.extend(['--resident-interface', str(args.resident_interface.resolve())])
    if not args.fresh_plan or creating:
        cmd.extend(['--input-plan', str(plan)])
    env = {k: v for k, v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_GRAPH_PROGRESS='1', TMP=str(out), TEMP=str(out))
    start = time.perf_counter()
    with (out / 'compile.log').open('wb') as log:
        if creating:
            subprocess.run(creating, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run(cmd, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = time.perf_counter() - start
    files = ['tasks.json', 'model.ftlpum', 'graph_plan.json']
    files.extend(t['image'] for t in json.loads((base / 'tasks.json').read_bytes()))
    same = {name: digest(base / name) == digest(out / name) for name in files}
    same['inputs'] = inputs(base) == inputs(out)
    report = dict(command=cmd, compiler=digest(args.compile), seconds=elapsed, same=same)
    if creating:
        report['create_plan'] = creating
        same['plan.mlir'] = digest(plan) == digest(base / 'plan.mlir')
    if args.opt:
        stage = out / 'stages'
        stage.mkdir()
        (stage / 'kernel.mlir').write_text(kernel, encoding='utf-8')
        report.update(check_disk_replay(args.opt, args.target_config, plan, stage, env,
                                        args.legacy_tensor, args.legacy_stream, logical_inputs,
                                        args.resident_interface))
        if args.legacy_stream:
            report['legacy_stream'] = digest(args.legacy_stream)
        if args.legacy_tensor:
            report['legacy_tensor'] = digest(args.legacy_tensor)
    (out / 'check.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(base.name, round(elapsed, 3), same, flush=True)
    if not all(same.values()):
        raise ValueError('physical graph or device program changed')


if __name__ == '__main__':
    main()
