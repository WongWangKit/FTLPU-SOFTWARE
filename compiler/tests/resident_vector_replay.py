"""Compile one resident Kernel and capture the actual ModelSession pipeline and ICU."""
import hashlib
import os
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute_resident_kernel(args, out, report):
    env = {k: v for k, v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1', FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='fifo')

    def run(area, name, *argv):
        exe = args.build_dir.resolve() / area / (name + ('.exe' if os.name == 'nt' else ''))
        report.setdefault('tools', {})[name] = sha(exe)
        with (out / (name + '.log')).open('wb') as log:
            subprocess.run([exe, *argv], cwd=out, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)

    run('compiler', 'ftlpu-compile', '--input', 'kernel.mlir', '--input-stage', 'kernel',
        '--target-config', args.target_config.resolve(), '--output', 'current.ftlpu',
        '--icu-compression', 'raw-macro', '--verify-icu-issues')
    run('runtime', 'compiled_stage_file_runner', 'current.ftlpu', 'inputs.txt', 'actual', 'runtime.pipeline.csv')
    run('runtime', 'ftlpu_icu_program_export', 'actual.runtime.ftlpu', 'runtime_icu_programs',
        '--pre-execution-dir', 'actual.pre_execution', '--compute-imem-segments')
