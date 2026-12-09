"""Replay explicit FP8 code/scale consumers through the shared paged projection."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from deepseek_v41_swa_test import Model
from deepseek_v41_qkv_norm_test import run
from deepseek_v41_qkv_reference import act_quant, project
from import_hf_decoder_layer import bf16, read_bf16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('opt', 'compiler', 'runner', 'target-config', 'output-dir'):
        parser.add_argument('--' + option, type=Path, required=True)
    args = parser.parse_args()
    opt, compiler, runner = args.opt.resolve(), args.compiler.resolve(), args.runner.resolve()
    target, out = args.target_config.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1', FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='wide')
    rng = np.random.default_rng(847)
    model = Model(out)
    x = bf16(rng.normal(size=(32, 32)).astype('f4'))
    model.input('x', x)
    model.types.update(code=model.ty(x.shape, 'f8E4M3FN'), scale=model.ty((32,1), 'f8E8M0FNU'))
    model.ops.append('%code, %scale = ftlpu.kernel.block_fp8_quantize %x : (' + model.types['x'] +
                     ') -> (' + model.types['code'] + ',' + model.types['scale'] + ')')
    references = []
    code, scale = act_quant(x)
    for name in ('q', 'kv'):
        w = rng.integers(0x20, 0x64, size=(128,32), dtype='u1')
        w |= rng.integers(0,2,size=w.shape,dtype='u1') * 128
        ws = rng.integers(121,128,size=(4,1),dtype='u1')
        weight = model.input(name+'w',w,'f8E4M3FN')
        scales = model.input(name+'s',ws,'f8E8M0FNU')
        model.op(name,'block_fp8_matmul',['code','scale',weight,scales],(32,128))
        references.append(project(code,scale,w,ws))
    model.write(['q','kv'])
    kernel = out/'kernel.mlir'
    plan = out/'plan.mlir'
    source = kernel.read_text().replace('module attributes {','module attributes {ftlpu.weight_page_rows=4:i64,',1)
    kernel.write_text(source)
    flags = ['--target-config',target,'--mxm-execution','ws','--icu-compression','raw-macro']
    strict = ['--require-resolved-handoffs']
    unbound = out/'unbound.kernel.mlir'
    unbound.write_text(re.sub(r' attributes \{ftlpu.logical_inputs=.*?\} \{', ' {', source))
    assert 'ftlpu.logical_inputs' not in unbound.read_text()
    run([opt,'--pipeline','ftlpu-kernel-to-plan','--input',unbound,'--output',plan,*strict,*flags],out/'plan.log',env)
    ir = plan.read_text()
    pages = [line for line in ir.splitlines() if 'fp8_weight_pages =' in line]
    assert len(pages)==2 and all('pages_per_group = 2 : i64' in line for line in pages), pages
    run([opt,'--pipeline','ftlpu-verify-plan','--input',plan,'--kernel-input',kernel,
         '--output',out/'verified.mlir',*strict,*flags],out/'verify.log',env)
    tensor, schedule, raw = out/'tensor.mlir', out/'schedule.mlir', out/'program.ftlpu'
    manifest=out/'parameter_paths.txt'
    manifest.write_text('\n'.join(Path(path).name for path in model.files)+'\n')
    bind = [opt,'--pipeline','ftlpu-plan-to-tensor','--kernel-input',unbound,'--logical-input-list',manifest,
            '--output',tensor,*strict,*flags]
    invalid = out/'invalid.mlir'
    invalid.write_text(ir.replace('scale_row_bytes = 1 : i64','scale_row_bytes = 2 : i64',1))
    assert invalid.read_text()!=ir
    rejected = subprocess.run([*bind,'--input',invalid],env=env,capture_output=True)
    assert rejected.returncode and b'page domain' in rejected.stderr, rejected.stderr[-1500:]
    oversized=pages[0].replace('columns_per_page = 64', 'columns_per_page = 128').replace(
        'pages_per_group = 2','pages_per_group = 1')
    assert oversized!=pages[0]
    invalid.write_text(ir.replace(pages[0],oversized,1))
    rejected=subprocess.run([*bind,'--input',invalid],env=env,capture_output=True)
    assert rejected.returncode and b'exceeds the target weight slot' in rejected.stderr, rejected.stderr[-1500:]
    run([*bind,'--input',plan],out/'bind.log',env)
    run([opt,'--pipeline','ftlpu-tensor-to-schedule','--input',tensor,'--output',schedule,*flags],out/'schedule.log',env)
    run([compiler,'--input-stage','schedule','--input',schedule,'--output',raw,*flags],out/'assemble.log',env)
    run([compiler,'--input-stage','kernel','--input',kernel,'--output',out/'one.ftlpu',*strict,*flags],out/'one.log',env)
    assert raw.read_bytes()==(out/'one.ftlpu').read_bytes()
    run([runner,raw,out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'runtime.log',env)
    runtime=(out/'runtime.log').read_text()
    assert 'weight_page_prefetches=4 ' in runtime and 'host_operations=0 ' in runtime, runtime
    errors = []
    for i, ref in enumerate(references):
        actual = read_bf16(out/f'actual.{i}.bin',ref.shape)
        error = float(np.linalg.norm(actual-ref)/np.linalg.norm(ref))
        assert np.isfinite(actual).all() and error<.01, error
        errors.append(error)
    (out/'result.json').write_text(json.dumps(dict(relative_l2=errors,page_contracts=pages,
        cycles=int(re.search(r'^cycles=(\d+)',(out/'runtime.log').read_text(),re.M)[1])),indent=2))


if __name__ == '__main__':
    main()
