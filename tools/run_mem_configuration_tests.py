"""Run declared model scopes with a matching physical MEM CModel build.

This driver only invokes the formal C++ compiler, runtime and existing Python
fixtures/oracles. It does not select layouts, tile operators, or schedule work.
Each MEM configuration owns a separate fixed result directory.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    'Q25-P': 'qwen25_prefill', 'Q25-D': 'qwen25_decode',
    'Q35-L': 'qwen35_linear', 'Q35-F': 'qwen35_full_attention',
    'DS-MHC': 'deepseek_mhc', 'DS-NORM': 'deepseek_norm',
    'DS-SWA': 'deepseek_swa', 'GLM-QKV': 'glm_prefill/projections',
    'GLM-CORE': 'glm_prefill',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--slices', type=int, required=True, help='MEM slices per hemisphere')
    p.add_argument('--toolchain', type=Path, required=True)
    p.add_argument('--target-config', type=Path)
    p.add_argument('--case', choices=CASES, required=True)
    p.add_argument('--output-root', type=Path)
    a = p.parse_args()
    toolchain = a.toolchain.resolve()
    target = (a.target_config or ROOT.parent / f'FTLPU-CMODEL/config/ftlpu-lpu32-mem{a.slices}.json').resolve()
    hardware = json.loads(target.read_text(encoding='utf-8'))
    if hardware['mem']['slices_per_hemisphere'] != a.slices:
        raise ValueError('--slices and target configuration disagree')
    result_root = (a.output_root or ROOT / f'results/mem_parameterization/mem{a.slices}').resolve()
    out = result_root / CASES[a.case]
    out.mkdir(parents=True, exist_ok=True)
    extension = '.exe' if os.name == 'nt' else ''
    compiler = toolchain / 'compiler' / ('ftlpu-compile' + extension)
    opt = compiler.with_name('ftlpu_opt' + extension)
    runner = toolchain / 'runtime' / ('compiled_stage_file_runner' + extension)
    qwen_runner = runner.with_name('compiled_qwen_real_decoder_layer_runtime_test' + extension)
    exporter = runner.with_name('ftlpu_icu_program_export' + extension)
    py = sys.executable
    example = ROOT / 'compiler/examples/qwen2_5_1_5b_decoder_layer/decoder_layer_seq32.stablehlo.mlir'
    def script(name, *args):
        return [py, str(ROOT / 'compiler/tests' / name), *map(str, args)]
    common = ['--build-dir', toolchain, '--target-config', target, '--output-dir', out]
    q35 = ['--opt', opt, '--compile', compiler, '--runner', runner,
           '--target-config', target, '--output-dir', out, '--sxm-architecture', 'wide']
    ds = ['--package', ROOT / 'results/deepseek_v41_flash_layer0_qkv_prefill',
          '--norm-package', ROOT / 'results/deepseek_v41_flash_layer0_attention_rmsnorm',
          '--model-config', ROOT / 'results/deepseek_v41_flash_assessment/official_config.json']
    env = {k: v for k, v in os.environ.items() if not k.startswith('FTLPU_')}
    env['FTLPU_SESSION_PROGRESS'] = '1'
    if a.case == 'Q25-P':
        binary = out / 'decoder_layer.ftlpu'
        commands = [script('qwen2_5_1_5b_prefill_cmodel_fixture.py', '--output-dir', out / 'fixture'),
            list(map(str, [compiler, '--input', example, '--output', binary,
                '--target-config', target, '--weight-bank', '1', '--kv-cache-capacity', '256',
                '--icu-compression', 'raw-macro', '--mxm-execution', 'ws', '--ffn-schedule', 'fused',
                '--attention-schedule', 'tail', '--projection-rope-overlap', 'off', '--sxm-architecture', 'wide'])),
            list(map(str, [qwen_runner, binary, out / 'fixture'])),
            list(map(str, [exporter, out / 'linked.ftlpu', out / 'runtime_icu_programs',
                '--compute-imem-segments', '--pre-execution-dir', out / 'pre_execution_programs']))]
        env.update(FTLPU_QWEN_SXM_ARCHITECTURE='wide',
            FTLPU_QWEN_PIPELINE_CSV=str(out / 'runtime.pipeline.csv'),
            FTLPU_QWEN_C2C_LINKED_BINARY=str(out / 'linked.ftlpu'),
            FTLPU_QWEN_C2C_PRE_EXECUTION_DIR=str(out / 'pre_execution_programs'),
            FTLPU_QWEN_KV_DUMP_DIR=str(out / 'kv'), FTLPU_TRACE_QWEN_FINAL='1')
    elif a.case == 'Q25-D':
        commands = [script('qwen2_5_1_5b_decode_cmodel_test.py', '--opt', opt,
            '--compile', compiler, '--runtime-test', qwen_runner, '--icu-export', exporter,
            '--input', example, '--target-config', target, '--output-dir', out,
            '--mxm-execution', 'ws', '--sxm-architecture', 'wide', '--projection-rope-overlap', 'off')]
    elif a.case == 'Q35-L':
        commands = [script('qwen3_5_resident_decoder_layer_test.py', *q35,
            '--package', ROOT / 'results/qwen3_5_0_8b_decoder_layer_prefill/package',
            '--pipeline-csv', out / 'runtime.pipeline.csv')]
    elif a.case == 'Q35-F':
        commands = [script('qwen3_5_full_attention_decoder_layer_test.py', *q35,
            '--model-dir', ROOT / 'tmp/models/Qwen3.5-0.8B-layer3')]
    elif a.case == 'DS-MHC':
        commands = [script('deepseek_v41_mhc_test.py', *common,
            '--weights', ROOT / 'results/deepseek_v41_flash_layer0_mhc/weights')]
    elif a.case in ('DS-NORM', 'DS-SWA'):
        flags = ['--with-qkv-norm'] if a.case == 'DS-NORM' else ['--with-swa-core',
            '--swa-package', ROOT / 'results/deepseek_v41_flash_layer0_swa_prefill', '--rope-tile-overlap']
        commands = [script('deepseek_v41_attention_input_test.py', *common, *ds, *flags)]
    elif a.case == 'GLM-QKV':
        commands = [script('glm4_prefill_fixture.py', *common,
            '--checkpoint', ROOT / 'models/official_dense/glm4_9b',
            '--imported', ROOT / 'tmp/model_tests/glm4_9b/golden')]
    else:
        commands = [script('glm4_prefill_attention_test.py', *common,
            '--fixture', out / 'projections/fixture.npz')]
    # Compare generated physical headers before any numerical test. The formal
    # model entries also keep their normal ABI and hardware validation checks.
    doctor = [py, str(ROOT / 'tools/run_model_tests.py'), 'doctor', '--model', 'qwen2_5_1_5b',
              '--suite', 'prefill', '--build-dir', str(toolchain), '--target-config', str(target),
              '--sxm-architecture', 'wide']
    record = dict(case=a.case, slices_per_hemisphere=a.slices,
        started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), status='running',
        target_config=str(target), target_sha256=sha(target), toolchain=str(toolchain),
        executables={str(x.relative_to(toolchain)): sha(x) for x in toolchain.glob('*/*' + extension) if x.is_file()},
        commands=commands, environment_overrides={k:v for k,v in env.items() if k.startswith('FTLPU_')}, phases=[])
    receipt = result_root / (a.case + '.run.json')
    def save():
        receipt.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    save()
    for index, command in enumerate([doctor, *commands]):
        started = time.monotonic()
        log_path = out / (f'entry_phase_{index}.log')
        print(f'{a.case} phase {index}: {log_path}', flush=True)
        with log_path.open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        record['phases'].append(dict(command=command, returncode=result.returncode,
            seconds=time.monotonic()-started, log=str(log_path)))
        if result.returncode:
            record['status']='failed'; save()
            print(log_path.read_text(encoding='utf-8', errors='replace')[-6000:])
            raise SystemExit(result.returncode)
        save()
    record['status']='passed'; save()
    print(f'{a.case}: passed, {receipt}', flush=True)


if __name__ == '__main__':
    main()
