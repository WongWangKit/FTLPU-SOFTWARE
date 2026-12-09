"""Independent BF16 activation GEMMs through real raw-macro SXM/MXM."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from qwen3_5_logical_graph import LogicalGraph
from import_hf_decoder_layer import bf16


def batch_matmul(graph, name, lhs, rhs, transpose=False):
    shape = (lhs.shape[0], lhs.shape[1], rhs.shape[1] if transpose else rhs.shape[2])
    a, b, o = (graph.type(s, 'bf16') for s in (lhs.shape, rhs.shape, shape))
    source = f'''module {{ func.func @stage(%a: {a}, %b: {b}) -> {o} {{
      %o = ftlpu.kernel.batch_matmul %a, %b {{transpose_rhs = {str(transpose).lower()},
        role = "{'qk' if transpose else 'pv'}"}} : ({a}, {b}) -> {o}
      return %o : {o}
    }} }}'''
    return graph.run(name, source, [(lhs, 'bf16'), (rhs, 'bf16')], [(shape, 'bf16')])[0]


def run(command, log, env):
    with log.open('w') as stream:
        result = subprocess.run(list(map(str, command)), stdout=stream,
                                stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(log.read_text(errors='replace')[-8000:])


def compile_graph(graph, outputs, folder, build, target, *, fp32_spills=False, module_attrs=(), automatic_vector_policy=False, sxm_architecture='fifo'):
    folder.mkdir(parents=True, exist_ok=True)
    ext = '.exe' if sys.platform == 'win32' else ''
    exe = lambda area, name: build / area / (name + ext)
    env = dict(os.environ)
    for key in list(env):
        if key.startswith('FTLPU_'):
            env.pop(key)
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1', FTLPU_SESSION_PROGRESS='1',
               FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture, FTLPU_GRAPH_PROGRESS='1')
    logical = graph.write(folder / 'logical', outputs)
    kernel, binary = folder / 'kernel.mlir', folder / 'program.ftlpu'
    run([exe('compiler', 'ftlpu-graph-compile'), '--input', logical,
         '--output', kernel, '--emit-kernel', '--target-config', target], folder / 'graph.log', env)
    vector_policy='' if automatic_vector_policy else (
        'ftlpu.vector_fp32_ingress = true, ftlpu.vector_bf16_spill = true, '
        'ftlpu.vector_bf16_rne_spill = '+str(not fp32_spills).lower()+', ')
    kernel.write_text(kernel.read_text().replace('module {', 'module attributes {'
        'ftlpu.sxm_wide = '+str(sxm_architecture in ('fifo','wide')).lower()+', '+vector_policy+
        'ftlpu.common_barrier_protocol = true' + ''.join(', ' + attr for attr in module_attrs) + '} {', 1))
    run([exe('compiler', 'ftlpu-compile'), '--input', kernel, '--input-stage', 'kernel',
         '--output', binary, '--target-config', target, '--icu-compression', 'raw-macro',
         '--mxm-execution', 'ws', '--sxm-architecture', sxm_architecture], folder / 'compile.log', env)
    return exe, env, binary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('build-dir', 'target-config', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    out, build, target = a.output_dir.resolve(), a.build_dir.resolve(), a.target_config.resolve()
    rng = np.random.default_rng(409632)
    # Odd batch count tests the final mirrored pair; M=16 tests trimmed rows.
    q = bf16(rng.normal(0, .15, (3, 16, 128)).astype('f4'))
    k = bf16(rng.normal(0, .15, (3, 64, 128)).astype('f4'))
    v = bf16(rng.normal(0, .15, (3, 64, 128)).astype('f4'))
    graph = LogicalGraph()
    score = batch_matmul(graph, 'qk', q, k, True)
    result = batch_matmul(graph, 'pv', score, v)
    exe, env, binary = compile_graph(graph, [score.reshape(48, 64), result.reshape(48, 128)], out, build, target)
    flags = ['--target-config', target, '--icu-compression', 'raw-macro', '--mxm-execution', 'ws',
             '--sxm-architecture', env['FTLPU_FILE_RUNNER_SXM_ARCHITECTURE']]
    strict = ['--require-resolved-handoffs']
    opt = exe('compiler', 'ftlpu_opt')
    kernel = out / 'kernel.mlir'
    plan = out / 'paired_k_tiles.plan.mlir'
    tensor = out / 'paired_k_tiles.tensor.mlir'
    schedule = out / 'paired_k_tiles.schedule.mlir'
    run([opt, '--pipeline', 'ftlpu-kernel-to-plan', '--input', kernel, '--output', plan,
         *flags, *strict], out / 'plan.log', env)
    ir = plan.read_text()
    assert 'contract = "read_partitioned_k_sum"' in ir
    assert 'contract = "gather_compact_mirrored_region"' in ir
    bind = [opt, '--pipeline', 'ftlpu-plan-to-tensor', '--kernel-input', kernel,
            '--output', tensor, *flags, *strict]
    wrong = out / 'invalid_sum.plan.mlir'
    wrong.write_text(ir.replace('contract = "read_partitioned_k_sum"',
                                'contract = "read_serial_identity"', 1))
    rejected = subprocess.run([*bind, '--input', wrong], capture_output=True, env=env)
    assert rejected.returncode and b'error:' in rejected.stderr, rejected.stderr[-1500:]
    run([*bind, '--input', plan], out / 'bind.log', env)
    run([opt, '--pipeline', 'ftlpu-tensor-to-schedule', '--input', tensor,
         '--output', schedule, *flags], out / 'schedule.log', env)
    split = out / 'paired_k_tiles.ftlpu'
    run([exe('compiler', 'ftlpu-compile'), '--input-stage', 'schedule', '--input', schedule,
         '--output', split, *flags], out / 'assemble.log', env)
    assert split.read_bytes() == binary.read_bytes()
    binary = split
    run([exe('runtime', 'compiled_stage_file_runner'), binary, out / 'inputs.txt',
         out / 'actual', out / 'runtime.pipeline.csv'], out / 'execution.log', env)
    expected_score = bf16(q @ k.transpose(0, 2, 1))
    expected = [expected_score, bf16(expected_score @ v)]
    errors = []
    for i, reference in enumerate(expected):
        actual = (np.fromfile(out / f'actual.{i}.bin', '<u2').astype('u4') << 16).view('f4').reshape(reference.shape)
        error = float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))
        assert np.isfinite(actual).all() and error < .02, (i, error)
        # Perturbation/isolation: reference batches use independent random operands.
        assert all(np.linalg.norm(actual[b] - reference[b]) < np.linalg.norm(actual[b] - reference[(b+1)%3]) for b in range(3))
        errors.append(error)
    (out / 'summary.json').write_text(json.dumps(dict(status='passed', nrmse=errors), indent=2))
    print('activation batch GEMM passed', errors)


if __name__ == '__main__':
    main()
