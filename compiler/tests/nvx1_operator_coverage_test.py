"""Exercise Kernel/Plan replay and real native images on both FIFO geometries."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def source(op, shapes, result, attributes, root):
    params, types, operands, paths = [], [], [], []
    for i, (rows, cols, dtype) in enumerate(shapes):
        ty = f'tensor<{rows}x{cols}x{dtype}>'
        path = root/f'arg{i}.bin'
        path.write_bytes(bytes(rows*cols*(4 if dtype == 'f32' else 2)))
        paths.append(path.as_posix())
        name = f'%a{i}'
        params.append(f'{name}: {ty}')
        operands.append(name)
        types.append(ty)
    if op == 'vector_alu' and len(types) == 1:
        operands *= 2
        types *= 2
    out = f'tensor<{result}>'
    return (f'module {{ func.func @forward({", ".join(params)}) -> {out} attributes {{'
            f'ftlpu.artifact_directory="{root.as_posix()}",ftlpu.logical_inputs={json.dumps(paths)}'
            f'}} {{ %y = "ftlpu.kernel.{op}"({", ".join(operands)}) {{{attributes}}} : '
            f'({", ".join(types)}) -> {out}\nreturn %y : {out}\n}} }}')


def alu(kind, unary=True):
    return f'kind="{kind}",use_immediate={str(unary).lower()},immediate=0.0:f32,reduce=false'


def cases(word):
    for n in (1, word-1, word, word+1, word*2, word+7, 128):
        yield f'add{n}', 'elementwise', [(3, n, 'bf16')]*2, f'3x{n}xbf16', 'kind="add"'
    yield 'log', 'vector_alu', [(3, word, 'f32')], f'3x{word}xf32', alu('log')
    yield 'scan', 'vector_alu', [(5, 2, 'f32')], '5x2xf32', alu('cumsum_rows')
    yield 'l2', 'l2_norm', [(3, 32, 'bf16')], '3x32xbf16', 'axis=-1:i64,epsilon=1.0e-5:f32,scale=1.0:f32'
    yield 'gate', 'sigmoid_multiply', [(3, word, 'bf16')]*2, f'3x{word}xbf16', ''
    yield 'softmax', 'softmax', [(3, word+1, 'f32')], f'3x{word+1}xf32', 'axis=-1:i64,scale=1.0:f32,causal=false'


    controls = (32, 2, 'f32')
    keys, state, weights = (32, 64, 'bf16'), (64, 32, 'f32'), (64, 32, 'bf16')
    yield 'causal', 'vector_alu', [controls], '1024x2xf32', alu('causal_exp_difference')
    for kind, a, b in (
        ('weighted_gram', keys, (1024, 2, 'f32')),
        ('cross_gram', keys, keys),
        ('gram_row_scale', state, controls),
        ('head_scale', keys, controls),
        ('head_mask', state, (32, 32, 'bf16')),
        ('unit_lower_solve', state, state),
        ('unit_lower_solve_blocked', state, state),
        ('unit_lower_inverse', state, state),
        ('head_matmul', state, state),
        ('head_last_row_scale_transpose', keys, weights),
        ('head_cross_product', weights, state),
    ):
        out = '64x32xbf16' if kind.endswith('transpose') else '64x32xf32'
        yield kind, 'vector_alu', [a, b], out, alu(kind, False)


def run(compiler, target, folder, selected):
    cfg = json.loads(target.read_bytes())
    word = cfg['topology']['tiles_per_slice'] * cfg['topology']['lanes_per_tile']
    errors = {}
    for name, *case in cases(word):
        if selected and name not in selected:
            continue
        out = folder / name
        out.mkdir(parents=True, exist_ok=True)
        (out/'kernel.mlir').write_text(source(*case, out), encoding='utf8')
        cmd = [compiler, '--input', 'kernel.mlir', '--input-stage', 'kernel', '--output', 'program.ftlpu',
               '--target-config', target, '--icu-compression', 'raw-macro', '--verify-icu-issues']
        try:
            with (out/'compile.log').open('wb') as log:
                subprocess.run(cmd, cwd=out, check=True, stdout=log, stderr=subprocess.STDOUT)
                data = (out/'program.ftlpu').read_bytes()
                assert b'NVX1' in data
                schedule = (out/'decoder_layer.schedule.mlir').read_text()
                assert 'ftlpu.schedule.native_vxm_frames ' in schedule and 'ftlpu.schedule.vxm ' not in schedule
                if name.startswith('add'):
                    assert 'global_word = 353 ' in schedule
                if name == 'log':
                    assert 'local_words = array<i32: 32, 0, 0, 38,' in schedule
                subprocess.run(cmd+['--input-plan', 'plan.mlir'], cwd=out, check=True, stdout=log, stderr=subprocess.STDOUT)
                assert data == (out/'program.ftlpu').read_bytes()
            print(name, 'passed', flush=True)
        except (subprocess.CalledProcessError, AssertionError) as error:
            errors[name] = (type(error).__name__, (out/'compile.log').read_text(errors='replace')[-480:])
    if errors:
        raise AssertionError(errors)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compile', type=Path, required=True)
    p.add_argument('--target-config', type=Path, required=True)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--case', action='append')
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(args.compile.resolve(), args.target_config.resolve(), (args.output_dir or Path(tmp)).resolve(), args.case)
