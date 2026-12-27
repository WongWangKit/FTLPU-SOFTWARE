"""Run declared model scopes with a matching physical MEM CModel build.

This driver only invokes the formal C++ compiler, runtime and existing Python
fixtures/oracles. It does not select layouts, tile operators, or schedule work.
Each MEM configuration owns a separate fixed result directory.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import model_evidence as evidence

CASES = {
    'Q25-P': 'qwen25_prefill', 'Q25-P-PLANAR': 'qwen25_planar_prefill', 'Q25-D': 'qwen25_decode',
    'Q35-L': 'qwen35_linear', 'Q35-F': 'qwen35_full_attention',
    'Q35-F-PLANAR': 'qwen35_planar_full_attention',
    'DS-MHC': 'deepseek_mhc', 'DS-NORM': 'deepseek_norm',
    'DS-SWA': 'deepseek_swa', 'GLM-QKV': 'glm_prefill/projections',
    'GLM-CORE': 'glm_prefill', 'GLM-FLASH': 'glm_prefill', 'GLM-P-PLANAR': 'glm_planar_prefill',
    'Q35-L-D': 'qwen35_linear_decode', 'Q35-F-D': 'qwen35_full_attention_decode',
    'GLM-D': 'glm_decode', 'DS-MHC-D': 'deepseek_mhc_decode',
    'DS-NORM-D': 'deepseek_norm_decode', 'DS-SWA-D': 'deepseek_swa_decode',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_receipt(path):
    """An interrupted writer may leave a missing or incomplete receipt."""
    try:
        receipt = json.loads(path.read_bytes())
        return receipt if isinstance(receipt, dict) else {}
    except (OSError, ValueError):
        return {}


def reusable_qwen25(out, summary, suite, hardware):
    """Decode consumes the device prefill from this same invocation."""
    runs = [(out, summary, suite)]
    if suite == 'decode':
        runs.append((out/'prefix', read_receipt(out/'prefix/summary.json'), 'prefill'))
    try:
        for folder, row, stage in runs:
            epochs = row.get('execution_epochs')
            if (row.get('status') != 'passed' or row.get('suite') != stage
                    or row.get('sxm_architecture') != hardware['sxm']['transpose_architecture']
                    or type(epochs) is not int or epochs < 1
                    or row.get('program_sha256') != sha(evidence.checked_file(folder/'device.ftlpu'))):
                return False
            evidence.checked_file(folder/'result.runtime.ftlpu')
            rows = 32 if stage == 'prefill' else 1
            evidence.check_qwen25_native(row, rows)
            if evidence.checked_file(folder/'result.0.bin').stat().st_size != rows * 1536 * 2:
                return False
            for name in ('result.state.kv.key.bin', 'result.state.kv.value.bin'):
                state = evidence.checked_file(folder/name)
                if state.stat().st_size != 256 * 256 * 2:
                    return False
                if stage == 'decode':
                    size = 32 * 256 * 2
                    if state.read_bytes()[:size] != (folder/'prefix'/name).read_bytes()[:size]:
                        return False
        for folder, row, _ in runs:
            evidence.trace(folder/'pipeline.csv')
            for block in range(row['execution_epochs']):
                evidence.icu(folder/'icu'/str(block)/'index.csv', target=hardware['target']['name'])
    except (OSError, ValueError, csv.Error, evidence.MissingEvidence):
        return False
    return True


def acquire_case_lock(path):
    """Hold an OS lock for the complete compile/execute/export transaction."""
    path.parent.mkdir(parents=True,exist_ok=True)
    handle=path.open('a+b')
    if path.stat().st_size==0:handle.write(b'\0');handle.flush()
    waited=False;deadline=time.monotonic()+86400
    while True:
        try:
            handle.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            return handle,waited
        except OSError:
            waited=True
            if time.monotonic()>deadline:
                handle.close();raise TimeoutError('Case result directory remains locked: '+str(path))
            time.sleep(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--slices', type=int, required=True, help='MEM slices per hemisphere')
    p.add_argument('--toolchain', type=Path, required=True)
    p.add_argument('--target-config', type=Path)
    p.add_argument('--case', choices=CASES, required=True)
    p.add_argument('--output-root', type=Path)
    p.add_argument('--projection-fixture', type=Path,
                   help='Existing hash-verified GLM QKV fixture for a core-only run')
    p.add_argument('--allow-cross-target-fixture', action='store_true')
    a = p.parse_args()
    toolchain = a.toolchain.resolve()
    target = (a.target_config or ROOT.parent / f'FTLPU-CMODEL/config/ftlpu-lpu32-mem{a.slices}.json').resolve()
    hardware = json.loads(target.read_text(encoding='utf-8'))
    if hardware['mem']['slices_per_hemisphere'] != a.slices:
        raise ValueError('--slices and target configuration disagree')
    result_root = (a.output_root or ROOT / f'results/mem_parameterization/mem{a.slices}').resolve()
    out = result_root / CASES[a.case]
    requested_at=time.time()
    # Keep this handle alive until main returns (or the OS closes the process).
    # A crash releases the lock; a leftover file is not a stale lock.
    case_lock,waited = acquire_case_lock(out/'.case.lock')
    out.mkdir(parents=True, exist_ok=True)
    if waited:
        prior_path=result_root/(a.case+'.run.json')
        prior=read_receipt(prior_path)
        summary=read_receipt(out/'summary.json')
        reusable=prior.get('status')=='passed' and summary.get('status')=='passed'
        reusable &= prior_path.is_file() and prior_path.stat().st_mtime>=requested_at
        reusable &= prior.get('toolchain')==str(toolchain) and prior.get('target_sha256')==sha(target)
        reusable &= bool(prior.get('executables')) and all((toolchain/name).exists() and sha(toolchain/name)==value
            for name,value in prior.get('executables',{}).items())
        if a.case in ('Q25-P', 'Q25-D'):
            suite = 'decode' if a.case == 'Q25-D' else 'prefill'
            reusable = reusable and reusable_qwen25(out, summary, suite, hardware)
        else:
            expected=summary.get('program_sha256',summary.get('compiler_binary_sha256',summary.get('signatures',{}).get('program')))
            program=out/('decoder_layer.ftlpu' if a.case=='Q35-L' else 'program.ftlpu')
            reusable &= bool(expected) and program.is_file() and sha(program)==expected
            reusable &= (out/'runtime.pipeline.csv').is_file() and (out/'runtime_icu_programs/index.csv').is_file()
        if summary.get('state_source'):
            reusable &= all((Path(summary['state_source'])/name).is_file() and sha(Path(summary['state_source'])/name)==value
                for name,value in summary.get('state_sha256',{}).items())
        state=summary.get('persistent_state',{})
        if isinstance(state,dict) and state.get('source'):
            source=Path(state['source'])/'actual.7.bin'
            reusable &= source.is_file() and sha(source)==state.get('sha256')
        if reusable:
            print(a.case+': concurrent identical invocation completed successfully; retained its receipt',flush=True)
            return
    extension = '.exe' if os.name == 'nt' else ''
    compiler = toolchain / 'compiler' / ('ftlpu-compile' + extension)
    opt = compiler.with_name('ftlpu_opt' + extension)
    runner = toolchain / 'runtime' / ('compiled_stage_file_runner' + extension)
    exporter = runner.with_name('ftlpu_icu_program_export' + extension)
    py = sys.executable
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
    if a.case in ('Q25-P', 'Q25-D'):
        env['FTLPU_SESSION_BENCHMARK'] = '1'
        commands = [script('qwen2_5_native_cache_test.py', '--compile', compiler,
            '--runner', runner, '--exporter', exporter, '--target-config', target, '--out', out,
            '--suite', 'prefill' if a.case == 'Q25-P' else 'decode')]
    elif a.case == 'Q25-P-PLANAR':
        commands = [script('qwen2_5_planar_decoder_layer_test.py', *common)]
    elif a.case == 'Q35-L':
        commands = [script('qwen3_5_resident_decoder_layer_test.py', *q35,
            '--package', ROOT / 'results/qwen3_5_0_8b_decoder_layer_prefill/package',
            '--pipeline-csv', out / 'runtime.pipeline.csv')]
    elif a.case == 'Q35-F':
        commands = [script('qwen3_5_full_attention_decoder_layer_test.py', *q35,
            '--model-dir', ROOT / 'tmp/models/Qwen3.5-0.8B-layer3')]
    elif a.case == 'Q35-F-PLANAR':
        commands = [script('qwen3_5_planar_decoder_layer_test.py', *common,
            '--model-dir', ROOT / 'tmp/models/Qwen3.5-0.8B-layer3')]
    elif a.case in ('Q35-L-D','Q35-F-D','GLM-D'):
        model,prefill={'Q35-L-D':('qwen35-linear','Q35-L'),
            'Q35-F-D':('qwen35-full','Q35-F-PLANAR'),'GLM-D':('glm4','GLM-P-PLANAR')}[a.case]
        commands = [script('stateful_decoder_step_test.py',*common,'--model',model,
            '--prefill-dir',result_root/CASES[prefill])]
    elif a.case in ('DS-MHC','DS-MHC-D'):
        commands = [script('deepseek_v41_mhc_test.py', *common,
            '--weights', ROOT / 'results/deepseek_v41_flash_layer0_mhc/weights',
            *(['--tokens','1'] if a.case.endswith('-D') else []))]
    elif a.case in ('DS-NORM', 'DS-SWA','DS-NORM-D','DS-SWA-D'):
        flags = ['--with-qkv-norm'] if a.case.startswith('DS-NORM') else ['--with-swa-core',
            '--swa-package', ROOT / 'results/deepseek_v41_flash_layer0_swa_prefill', '--rope-tile-overlap']
        if a.case.endswith('-D'):flags += ['--tokens','1']
        if a.case=='DS-SWA-D':flags += ['--prefill-dir',result_root/CASES['DS-SWA']]
        commands = [script('deepseek_v41_attention_input_test.py', *common, *ds, *flags)]
    elif a.case == 'GLM-P-PLANAR':
        commands = [script('glm4_planar_decoder_layer_test.py', *common,
            '--checkpoint', ROOT / 'models/official_dense/glm4_9b',
            '--imported', ROOT / 'tmp/model_tests/glm4_9b/golden')]
    elif a.case == 'GLM-QKV':
        commands = [script('glm4_prefill_fixture.py', *common,
            '--checkpoint', ROOT / 'models/official_dense/glm4_9b',
            '--imported', ROOT / 'tmp/model_tests/glm4_9b/golden')]
    else:
        commands = [script('glm4_prefill_attention_test.py', *common,
            '--fixture', a.projection_fixture or out / 'projections/fixture.npz',
            '--strategy', 'flash' if a.case == 'GLM-FLASH' else 'all',
            *(['--allow-cross-target-fixture'] if a.allow_cross_target_fixture else []))]
    # Compare generated physical headers before any numerical test. The formal
    # model entries also keep their normal ABI and hardware validation checks.
    doctor = [py, str(ROOT / 'tools/run_model_tests.py'), 'doctor', '--model', 'qwen2_5_1_5b',
              '--suite', 'prefill', '--build-dir', str(toolchain), '--target-config', str(target)]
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
            record.update(status='failed',completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat()); save()
            print(log_path.read_text(encoding='utf-8', errors='replace')[-6000:])
            raise SystemExit(result.returncode)
        save()
    record.update(status='passed',completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat()); save()
    print(f'{a.case}: passed, {receipt}', flush=True)


if __name__ == '__main__':
    main()
