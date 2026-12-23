"""Replay independent VXM words and final-only reductions through raw-macro."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_qkv_norm_test import run
from deepseek_v41_swa_batch_decode_test import resident_utilization
from import_hf_decoder_layer import read_bf16


def check(build, target, folder, kind):
    folder.mkdir(exist_ok=True, parents=True)
    model = Model(folder, False)
    x = -np.random.default_rng(77).integers(1, 200, (32, 64)).astype('f4') / 128
    # Exactly representable inputs including all-negative max columns.
    reduce = kind in ('max', 'add')
    convert = kind == 'rne'
    if convert:
        # Halfway values with odd and even retained mantissas, both signs.
        bits = np.array([0x3f807fff, 0x3f808000, 0x3f808001, 0x3f818000,
                         0xbf808000, 0xbf818000, 0x3fff8000, 0xbfff8000], dtype='<u4')
        x = np.resize(bits.view('<f4'), x.shape)
    model.input('x', x, 'bf16' if kind == 'max' else 'f32')
    if convert:
        attrs = 'kind="multiply",reduce=false,use_immediate=true,immediate=1.0:f32'
        ref = np.resize(np.array([1., 1., 1+1/128, 1+2/128, -1., -1-2/128, 2., -2.],dtype='<f4'), x.shape)
    elif reduce:
        attrs = ('kind="multiply",reduce=true,use_immediate=true,immediate=1.0:f32,'
                 f'reduction_axis=0:i64,reduction_kind="{kind}"')
        if kind == 'max':
            attrs += ',reduction_seed_first=true'
        ref = (x.max if kind == 'max' else x.sum)(axis=0, keepdims=True)
    else:
        attrs = 'kind="multiply",reduce=false,use_immediate=true,immediate=0.5:f32'
        ref = x * np.float32(.5)
    model.op('answer', 'vector_alu', ['x', 'x'], ref.shape, attrs, 'bf16' if convert else 'f32')
    model.write(['answer'], vxm_output_each=True, vxm_rne_boundaries=convert)
    env = {k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env['FTLPU_FILE_RUNNER_MODEL_SESSION'] = '1'  # The runner uses its compiled SXM architecture.
    compile_cmd = [build/'compiler/ftlpu-compile.exe', '--input', folder/'kernel.mlir',
                   '--input-stage', 'kernel', '--target-config', target,
                   '--require-resolved-handoffs', '--icu-compression', 'raw-macro']
    plan = folder/'symbolic.plan.mlir'
    run([*compile_cmd, '--emit-plan', '--output', plan], folder/'plan.log', env)
    run([*compile_cmd, '--input-plan', plan, '--output', folder/'program.ftlpu'], folder/'compile.log', env)
    run([*compile_cmd, '--output', folder/'oneshot.ftlpu'], folder/'oneshot.log', env)
    assert (folder/'program.ftlpu').read_bytes() == (folder/'oneshot.ftlpu').read_bytes()
    run([build/'runtime/compiled_stage_file_runner.exe',folder/'program.ftlpu',folder/'inputs.txt',
         folder/'actual',folder/'runtime.pipeline.csv'],folder/'execution.log',env)
    run([build/'runtime/ftlpu_icu_program_export.exe',folder/'actual.runtime.ftlpu',folder/'runtime_icu_programs',
         '--pre-execution-dir',folder/'actual.pre_execution','--compute-imem-segments'],folder/'export.log',env)
    actual = (read_bf16(folder/'actual.0.bin',ref.shape) if convert else
              np.fromfile(folder/'actual.0.bin','<f4').reshape(ref.shape))
    np.testing.assert_array_equal(actual, ref)
    with (folder/'runtime_icu_programs'/'vxm_program.csv').open() as stream:
        commands = list(csv.DictReader(stream))
    assert len(commands) == 2 and all(int(c['repeat']) == 32 and
        int(c['flags']) == (3 if reduce else 6) for c in commands), commands[:3]
    summary = dict(status='passed', op=kind, commands=len(commands), checked=int(ref.size),
                   max_abs_error=float(abs(actual-ref).max()))
    summary.update(resident_utilization(folder,target,conversion_only=convert))
    assert summary['utilization']['vxm_busy_slot_cycles']==(0 if convert else 128)
    assert (folder/'actual.runtime.ftlpu').read_bytes()==(folder/'program.ftlpu').read_bytes()
    (folder/'summary.json').write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir',type=Path,default=root/'build-ftlpu-vs2026-direct')
    parser.add_argument('--target-config',type=Path,default=root/'results/deepseek_v41_flash_layer0_attention_mhc_prefill/target_config.json')
    parser.add_argument('--output-dir',type=Path,default=root/'results/deepseek_v41_decode_cmodel_check/vxm_repeat')
    parser.add_argument('--op',choices=['multiply','max','add','rne'])
    args = parser.parse_args()
    for kind in ([args.op] if args.op else ['multiply','max','add','rne']):
        check(args.build_dir.resolve(),args.target_config.resolve(),args.output_dir.resolve()/kind,kind)
