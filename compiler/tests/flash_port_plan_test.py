"""Check native Q and K/V tile lifetimes across three linked Flash readers."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from deepseek_v41_mhc_test import metric
from deepseek_v41_qkv_norm_test import run
from deepseek_v41_qkv_reference import project_bf16_activation
from deepseek_v41_swa_test import Model
from dense_attention_core_test import reference
from import_hf_decoder_layer import bf16, read_bf16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('opt', 'compiler', 'runner', 'target-config', 'output-dir'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(exist_ok=True, parents=True)
    model = Model(out, quantize_activation=False)
    rng = np.random.default_rng(354)
    x = bf16(rng.normal(0, .1, (32, 64)).astype('f4'))
    model.input('x', x)
    shape = (1, 32, 2, 64)
    projected = {}
    for name in ('a', 'b'):
        w = rng.integers(0x20, 0x60, (128, 64), dtype='u1')
        w |= rng.integers(0, 2, w.shape, dtype='u1') * 128
        scale = np.full((4, 2), 123, dtype='u1')
        weights = model.input(name+'_w', w, 'f8E4M3FN')
        scales = model.input(name+'_scales', scale, 'f8E8M0FNU')
        flat = model.projection(name+'_projection', 'x', weights, scales, 32, 128)
        model.reshape(name, flat, shape)
        projected[name] = project_bf16_activation(x, w, scale).reshape(shape)
    cases = [('a', 'a', 'b'), ('b', 'a', 'b'), ('a', 'b', 'a')]
    outputs = [model.op('attn'+str(i), 'flash_attention', inputs, shape,
                        'scale=1.25e-1:f32,causal=true,query_position=0:i64')
               for i, inputs in enumerate(cases)]
    model.write(outputs)
    opt, compiler = args.opt.resolve(), args.compiler.resolve()
    flags = ['--target-config', args.target_config.resolve(), '--icu-compression', 'raw-macro',
             '--mxm-execution', 'ws']
    env = {k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env['FTLPU_FILE_RUNNER_MODEL_SESSION'] = '1'
    kernel, plan, tensor, sched = [out/(name+'.mlir') for name in ('kernel','plan','tensor','schedule')]
    run([opt, '--pipeline','ftlpu-kernel-to-plan','--require-resolved-handoffs','--input',kernel,'--output',plan,*flags],out/'plan.log',env)
    ir = plan.read_text()
    verify = [opt, '--pipeline', 'ftlpu-verify-plan']
    run([*verify, '--input', plan, '--kernel-input', kernel, '--output', out/'checked.mlir', *flags],
        out/'verify.log', env)
    # A named reader can still hide a physical probe in its native tile.
    marked = ir.replace('ftlpu.plan.tile = ', 'ftlpu.plan.legacy_port_probe, ftlpu.plan.tile = ', 1)
    assert marked != ir
    probe = out/'legacy_probe.mlir'
    probe.write_text(marked)
    rejected = subprocess.run([*verify, '--input', probe, '--output', out/'invalid.checked.mlir', *flags],
                              capture_output=True, env=env)
    assert rejected.returncode and b'1 native tile port interfaces' in rejected.stderr
    rejected = subprocess.run([opt, '--pipeline', 'ftlpu-plan-to-tensor',
                               '--input', probe, '--kernel-input', kernel, '--output', out/'rejected.tensor.mlir',
                               *flags], capture_output=True, env=env)
    assert rejected.returncode and b'1 native tile port interfaces' in rejected.stderr
    edges = [l for l in ir.splitlines() if '"ftlpu.plan.handoff"' in l]
    for i, name in enumerate(outputs):
        for port, action in enumerate(('read_flash_query_words',
                                       *(['read_resident_flash_kv' if i==1 else 'gather_flash_kv_tile']*2))):
            matches = [l for l in edges if f'consumer = "{name}.tiles", input = {port} ' in l]
            assert matches and all(f'contract = "{action}"' in l for l in matches), (name, port, matches)
    for field in ('exclude_flash_workspaces', 'resident_from', 'even_head_side'):
        bad = out/'invalid.mlir'
        bad.write_text(ir.replace(field,'removed_field',1))
        proc = subprocess.run([opt,'--pipeline','ftlpu-verify-plan','--input',bad,
                               '--output',out/'invalid.checked.mlir',*flags],env=env,capture_output=True)
        assert proc.returncode and b'Flash' in proc.stderr, field
    run([opt,'--pipeline','ftlpu-plan-to-tensor','--require-resolved-handoffs','--input',plan,'--kernel-input',kernel,
         '--output',tensor,*flags],out/'bind.log',env)
    physical = tensor.read_text()
    marked = physical.replace('ftlpu.plan.tile = ', 'ftlpu.plan.legacy_port_probe, ftlpu.plan.tile = ', 1)
    assert marked != physical
    forged = out/'unresolved.tensor.mlir'
    forged.write_text(marked)
    rejected = subprocess.run([opt, '--pipeline', 'ftlpu-tensor-to-schedule', '--input', forged,
                               '--output', out/'rejected.schedule.mlir', *flags], capture_output=True, env=env)
    assert rejected.returncode and b'1 native tile port interfaces' in rejected.stderr
    run([opt,'--pipeline','ftlpu-tensor-to-schedule','--input',tensor,'--output',sched,*flags],out/'schedule.log',env)
    raw = out/'program.ftlpu'
    run([compiler,'--input-stage','schedule','--input',sched,'--output',raw,*flags],out/'assemble.log',env)
    run([compiler,'--input-stage','kernel','--input',kernel,'--output',out/'one.ftlpu',*flags],out/'one.log',env)
    assert raw.read_bytes()==(out/'one.ftlpu').read_bytes()
    run([args.runner.resolve(),raw,out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'runtime.log',env)
    results = []
    for i,inputs in enumerate(cases):
        expected = reference(*(projected[name] for name in inputs), .125, True, 0)
        m = metric(read_bf16(out/f'actual.{i}.bin',shape),expected)
        assert m['finite'] and m['relative_l2']<.01 and m['cosine']>.9999, m
        results.append(m)
    (out/'numerics.json').write_text(json.dumps(results,indent=2))

    # Persist an alternative legal decision for the second reader. Replaying
    # it must really reload K, even though the preceding K tile is resident.
    before, = [line for line in edges if 'consumer = "attn1.tiles", input = 1 ' in line]
    after = re.sub(r', resident_from = \d+ : i64', '', before).replace(
        '"read_resident_flash_kv"', '"gather_flash_kv_tile"').replace('kind = "direct_read"', 'kind = "copy"')
    alternate = out/'prepare_key.mlir'
    alternate.write_text(ir.replace(before, after))
    run([opt,'--pipeline','ftlpu-plan-to-tensor','--require-resolved-handoffs','--input',alternate,'--kernel-input',kernel,
         '--output',tensor,*flags],out/'prepare_key_bind.log',env)
    run([opt,'--pipeline','ftlpu-tensor-to-schedule','--input',tensor,'--output',sched,*flags],
        out/'prepare_key_schedule.log',env)
    prepared = out/'prepare_key.ftlpu'
    run([compiler,'--input-stage','schedule','--input',sched,'--output',prepared,*flags],out/'prepare_key_assemble.log',env)
    assert prepared.read_bytes()!=raw.read_bytes()
    cli_image = out/'prepare_key_cli.ftlpu'
    run([compiler,'--input-stage','kernel','--input',kernel,'--input-plan',alternate,
         '--require-resolved-handoffs','--output',cli_image,*flags],out/'prepare_key_cli.log',env)
    assert prepared.read_bytes()==cli_image.read_bytes()
    run([args.runner.resolve(),prepared,out/'inputs.txt',out/'prepared',out/'prepare_key.pipeline.csv'],
        out/'prepare_key_runtime.log',env)
    for i in range(len(outputs)):
        assert (out/f'prepared.{i}.bin').read_bytes()==(out/f'actual.{i}.bin').read_bytes()


if __name__=='__main__':
    main()
