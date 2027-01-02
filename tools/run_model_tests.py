#!/usr/bin/env python3
"""List, diagnose, and run the registered FTLPU model-level CModel tests.

Examples (from any working directory):
  python tools/run_model_tests.py list
  python tools/run_model_tests.py doctor --model qwen2_5_1_5b
  python tools/run_model_tests.py run --model qwen2_5_1_5b
  python tools/run_model_tests.py run --model glm_edge_1_5b --suite official --download

Each suite declares its actual coverage. These are decoder-layer tests, not
complete multi-layer text generation. Existing numerical harnesses remain the
authority for pass/fail; a compiled or skipped case is never a numerical pass.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import model_evidence as evidence
sys.path.insert(0, str(ROOT / 'compiler/tools'))
from model_test_outputs import OutputContract, TestOutput

ATTENTION_SUITES = ('attention-prefill', 'attention-decode')

DENSE = {
    'llama3_2_1b': 'Llama-3.2-1B', 'ministral3_3b': 'Ministral-3-3B',
    'phi4_mini': 'Phi-4-mini', 'smollm3_3b': 'SmolLM3-3B',
    'glm_edge_1_5b': 'GLM-Edge-1.5B', 'minicpm4_0_5b': 'MiniCPM4-0.5B',
}
CATALOG = {
    'qwen2_5_1_5b': dict(label='Qwen2.5-1.5B', suites=('prefill', 'decode', 'compile'),
                        scope='full-size synthetic layer; seq32 prefill / past32 decode1'),
    'qwen3_0_6b': dict(label='Qwen3-0.6B', suites=('prefill', 'compile'),
                      scope='full-size synthetic layer with Q/K norm; seq32 prefill'),
    'qwen3_5_0_8b': dict(label='Qwen3.5-0.8B', suites=('smoke', 'prefill', 'official', 'compile'),
                        scope='linear-attention layer only; mini synthetic smoke / official seq32'),
    **{name: dict(label=label, suites=('prefill', 'official', 'compile'),
                  scope='full-size nonzero-Q/K synthetic / official layer0 seq32')
       for name, label in DENSE.items()},
    'glm4_9b': dict(label='GLM-4-9B', suites=('prefill', 'official', 'decode', *ATTENTION_SUITES),
                   scope='official full-size layer0 seq32; partial RoPE, QKV bias, attention and FFN; W8A16'),
    'deepseek_native': dict(label='Native DeepSeek', suites=(), scope='not integrated into ICU/FU model tests'),
    'glm5_native': dict(label='Native GLM-5', suites=(), scope='not integrated; GLM-Edge coverage does not cover GLM-5'),
}
TOOL_NAMES = {'opt': ('compiler', 'ftlpu_opt'), 'compile': ('compiler', 'ftlpu-compile'),
              'graph': ('compiler', 'ftlpu-graph-compile'),
              'export': ('runtime', 'ftlpu_icu_program_export'),
              'dense': ('runtime', 'hf_decoder_layer_model_session_test'),
              'qwen2': ('runtime', 'compiled_qwen2_5_1_5b_decoder_layer_seq32_runtime_test'),
              'qwen3': ('runtime', 'compiled_qwen3_0_6b_decoder_layer_seq32_runtime_test'),
              'decode': ('runtime', 'compiled_qwen_real_decoder_layer_runtime_test'),
              'package': ('runtime', 'resident_stage_pair_runner'),
              'stage': ('runtime', 'compiled_stage_file_runner')}
BUILD_TARGETS = {key: name.replace('ftlpu-compile', 'ftlpu_compile')
                 for key, (_, name) in TOOL_NAMES.items()}
BUILD_TARGETS['graph'] = 'ftlpu_graph_compile'


def read_cache(build):
    path = build / 'CMakeCache.txt'
    if not path.is_file():
        return {}
    return {line.split(':', 1)[0]: line.split('=', 1)[1]
            for line in path.read_text(encoding='utf-8', errors='replace').splitlines()
            if ':' in line and '=' in line and not line.startswith(('#', '//'))}


def default_build():
    for name in ('build', 'build-ftlpu-vs2026-direct', 'build-ftlpu-vs2026', 'build-vs2026'):
        path = ROOT / name
        cache = read_cache(path)
        if cache.get('CMAKE_HOME_DIRECTORY') and Path(cache['CMAKE_HOME_DIRECTORY']).resolve() == ROOT:
            return path
    return ROOT / 'build'


def executable(build, config, key):
    folder, name = TOOL_NAMES[key]
    suffix = '.exe' if os.name == 'nt' else ''
    candidates = [build / folder / config / (name + suffix), build / folder / (name + suffix)]
    return next((path for path in candidates if path.is_file()), candidates[1])


def tool_keys(model, suite, pipeline=True):
    keys = {'compile'}
    if model == 'glm4_9b' and (suite in ATTENTION_SUITES or suite == 'decode'):
        return keys | {'graph', 'stage', 'export'}
    if model == 'qwen3_5_0_8b':
        keys.add('opt')
        keys.add('graph')
        if suite != 'compile': keys.add('stage')
    elif model.startswith('qwen'):
        if suite == 'decode': keys.update(('opt', 'decode', 'export'))
        elif suite != 'compile': keys.add('decode' if model.startswith('qwen2') else 'qwen3')
    elif suite == 'official': keys.add('dense')
    elif suite != 'compile': keys.add('dense')
    if pipeline and suite != 'compile' and model != 'qwen3_0_6b': keys.add('export')
    return keys


def result_directory(a, model):
    if a.output_root:
        return a.output_root / model / a.suite
    if model == 'qwen2_5_1_5b' and a.suite in ('prefill', 'decode'):
        return ROOT / 'results' / ('qwen2_5_decoder_layer_' + a.suite)
    if model == 'qwen3_5_0_8b' and a.suite in ('official', 'prefill'):
        return ROOT / 'results/qwen3_5_0_8b_decoder_layer_prefill/continuous'
    if model == 'glm4_9b':
        if a.suite in ATTENTION_SUITES:
            return ROOT / 'results' / ('glm4_9b_' + a.suite.replace('attention-', '') + '_attention_comparison')
        if a.suite == 'decode':
            return ROOT/'results/glm4_9b_decoder_layer_decode'
        return ROOT / 'results/glm4_9b_decoder_layer_prefill'
    return ROOT / 'results/model_tests' / model / a.suite


def checkpoint_directory(a, model):
    return a.checkpoint or a.checkpoint_root / model


def selected_models(a):
    if a.all:
        models = [name for name, spec in CATALOG.items() if a.suite in spec['suites']]
    else:
        models = a.model or ['qwen2_5_1_5b']
    for model in models:
        if model not in CATALOG: raise ValueError(f'Unknown model: {model}; use list')
        if a.suite not in CATALOG[model]['suites']:
            raise ValueError(f'{model} does not support {a.suite}; supported: {CATALOG[model]["suites"] or "none"}')
    if a.checkpoint and len(models) != 1:
        raise ValueError('--checkpoint requires one model; use --checkpoint-root for a batch')
    return list(dict.fromkeys(models))


def needs_checkpoint(model, suite):
    return (suite == 'official' or (model in ('qwen3_5_0_8b', 'glm4_9b') and suite == 'prefill')
            or (model == 'glm4_9b' and suite in ('decode', 'attention-decode')))


def output_contract(model, suite):
    if suite in ATTENTION_SUITES:
        outputs = [TestOutput('context', 'diagnostic')]
        if suite == 'attention-decode':
            outputs += [TestOutput('key_cache', 'persistent_state'), TestOutput('value_cache', 'persistent_state')]
        return OutputContract(*outputs).describe()
    states = ['recurrent_state', 'conv_state'] if model == 'qwen3_5_0_8b' else ['key_cache', 'value_cache']
    return dict(version=1, policy='required', result=['hidden'], persistent_state=states,
                diagnostic_intermediates=[],
                boundary='decoder layer; final hidden and persistent states are required',
                handoffs=['Q/K/V', 'context'] if model == 'glm4_9b' and suite == 'decode' else [],
                implementation='ModelPackage external_output/state bindings' if model != 'qwen3_5_0_8b'
                               else 'logical graph results: hidden, recurrent_state, conv_state')


def case_scope(model, suite):
    if suite in ATTENTION_SUITES:
        return ('GLM-4-9B attention core QK/softmax/PV; existing device-produced QKV fixture; '
                + ('seq32 causal prefill, no new KV' if suite == 'attention-prefill'
                   else 'past32 decode1, independent batch histories and KV append')
                + '; excludes projection, residual and FFN execution')
    if model == 'glm4_9b' and suite == 'decode':
        return 'GLM-4-9B W8A16 decoder layer0; past32 decode1; projections, attention and tail in three invocations'
    return CATALOG[model]['scope']


def render_hardware_header(target, build):
    """Use the actual CModel generator, including physical routes and ICU RAM."""
    cache = read_cache(build)
    cmodel = Path(cache.get('FTLPU_CMODEL_DIR', str(ROOT.parent/'FTLPU-CMODEL')))
    generator = cmodel/'cmake/FTLPUHardwareConfig.cmake'
    cmake = cache.get('CMAKE_COMMAND') or shutil.which('cmake')
    if not generator.is_file() or not cmake:
        raise ValueError(f'Cannot validate runtime hardware: missing CMake or {generator}')
    with tempfile.TemporaryDirectory(prefix='ftlpu-target-check-') as temporary:
        folder = Path(temporary)
        script = folder/'check.cmake'
        header = folder/'hardware_config.hpp'
        script.write_text('cmake_minimum_required(VERSION 3.20)\n'
                          'include("${FTLPU_GENERATOR}")\n'
                          'ftlpu_generate_hardware_config("${FTLPU_REQUESTED_CONFIG}" "${FTLPU_CHECK_HEADER}")\n',
                          encoding='utf-8')
        # The DDR timing policy is a CMake build option, not a field
        # in the target JSON. A stand-alone -P run has no build cache.
        timing = cache.get('FTLPU_DDR_TIMING')
        if timing is not None and timing not in ('AUTO', 'BANKED', 'FLAT'):
            raise ValueError(f'Invalid FTLPU_DDR_TIMING in {build}')
        options = [] if timing is None else ['-DFTLPU_DDR_TIMING='+timing]
        process = subprocess.run([str(cmake), *options, '-DFTLPU_GENERATOR='+str(generator.resolve()),
            '-DFTLPU_REQUESTED_CONFIG='+str(target.resolve()), '-DFTLPU_CHECK_HEADER='+str(header),
            '-P', str(script)], text=True, encoding='utf-8', errors='replace',
            capture_output=True, timeout=30)
        if process.returncode:
            raise ValueError('Hardware config validation failed: '+(process.stderr or process.stdout).strip()[-1500:])
        return header.read_text(encoding='utf-8')


def runtime_build_evidence(build, binary):
    """Resolve a configured build or a hash-verified frozen runtime copy."""
    relative_header = Path('generated/include/ftlpu/core/hardware_config.hpp')
    if (build/relative_header).is_file():
        return build, binary
    manifest_path = build/'manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        relative_binary = binary.relative_to(build).as_posix()
        item = next((value for key, value in manifest.get('files', {}).items()
                     if key.replace('\\', '/') == relative_binary), None)
        if item and binary.is_file():
            source = Path(item['source'])
            expected = item['sha256']
            if digest(binary) != expected or not source.is_file() or digest(source) != expected:
                raise ValueError(f'Frozen runtime hash mismatch: {binary}; recreate the matched toolchain')
            for parent in source.parents:
                if (parent/relative_header).is_file():
                    return parent, source
    raise ValueError(f'Cannot verify built hardware for {binary}: missing generated hardware_config.hpp '
                     'or hash-verified manifest pointing to its original build; use a configured, matching build')


def check_runtime_target(a, models, *, check_binaries=True, required_tools=None):
    """Reject incompatible/stale physical builds before model compilation."""
    if a.suite == 'compile' or not a.target_config.is_file():
        return []  # The compiler supports a dynamically selected target.
    tools = required_tools or {key for model in models for key in tool_keys(model, a.suite, not a.no_pipeline)}
    keys = sorted(key for key in tools if TOOL_NAMES[key][0] == 'runtime')
    issues, checked = [], set()
    for key in keys:
        binary = executable(a.build_dir, a.config, key)
        if check_binaries and not binary.is_file():
            continue  # check_environment reports the missing executable.
        try:
            build, source = runtime_build_evidence(a.build_dir, binary)
            header = build/'generated/include/ftlpu/core/hardware_config.hpp'
            if build not in checked:
                actual = header.read_text(encoding='utf-8')
                requested = render_hardware_header(a.target_config, build)
                if actual != requested:
                    constants = lambda text: dict(re.findall(r'inline constexpr std::size_t (\w+) = ([^;]+);', text))
                    left, right = constants(actual), constants(requested)
                    changes = [f'{name}: build={left.get(name)}, requested={value}'
                               for name, value in right.items() if left.get(name) != value]
                    detail = '; '.join(changes[:8]) or 'stream topology or other build-time hardware fields differ'
                    raise ValueError(f'Target differs from runtime build {build}: {detail}. '
                                     'Configure and build a separate directory with FTLPU_HARDWARE_CONFIG; '
                                     'changing the JSON alone does not rebuild CModel')
                checked.add(build)
            cache = read_cache(build)
            cmodel = Path(cache.get('FTLPU_CMODEL_DIR', str(ROOT.parent/'FTLPU-CMODEL')))
            contract_files = [header, cmodel/'include/ftlpu/core/hardware_params.hpp',
                              ROOT/'runtime/include/ftlpu/software/runtime/target_abi.hpp']
            if source.is_file():
                newer = [path for path in contract_files if path.is_file()
                         and path.stat().st_mtime_ns > source.stat().st_mtime_ns]
                if newer:
                    raise ValueError(f'Runtime build may be stale: {source} predates {newer[0]}; '
                                     'rebuild it before running a model')
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            issues.append(str(error))
    return list(dict.fromkeys(issues))


def check_environment(a, models, *, check_binaries=True):
    issues = []
    if not a.target_config.is_file(): issues.append(f'Missing target config: {a.target_config}')
    issues.extend(check_runtime_target(a, models, check_binaries=check_binaries))
    for dependency in ('numpy',):
        if importlib.util.find_spec(dependency) is None:
            issues.append(f'Missing Python dependency: {dependency}; python -m pip install {dependency}')
    if a.download and importlib.util.find_spec('requests') is None:
        issues.append('Missing Python dependency: requests; python -m pip install requests')
    for model in models:
        if a.suite in ATTENTION_SUITES:
            fixture = getattr(a, 'fixture', None) or ROOT/('results/glm4_9b_prefill_attention_comparison/projections/fixture.npz'
                if a.suite == 'attention-prefill' else 'results/glm4_9b_decoder_layer_decode_flash')
            if not fixture.exists(): issues.append(f'Missing verified attention fixture: {fixture}')
        if check_binaries:
            for key in sorted(tool_keys(model, a.suite, not a.no_pipeline)):
                path = executable(a.build_dir, a.config, key)
                if not path.is_file(): issues.append(f'Missing tool: {path}; build target {BUILD_TARGETS[key]}')
        if needs_checkpoint(model, a.suite):
            checkpoint = checkpoint_directory(a, model)
            if not a.download and not all((checkpoint / file).is_file() for file in ('config.json', 'model.safetensors', 'provenance.json')):
                issues.append(f'{model}: verified checkpoint missing at {checkpoint}; use --download or --checkpoint')
    return list(dict.fromkeys(issues))


def clean_environment(temp):
    environment = os.environ.copy()
    environment.pop("PYTHONOPTIMIZE", None)
    # Prevent diagnostic flags from turning a numerical run into link-only,
    # partial execution, direct uploads, or disabled validation.
    for key in list(environment):
        if key.startswith(('FTLPU_SESSION_', 'FTLPU_QWEN_', 'FTLPU_DENSE_', 'FTLPU_SKIP_QWEN_', 'FTLPU_DDR_', 'FTLPU_FILE_RUNNER_')):
            environment.pop(key)
    environment.update(TEMP=str(temp), TMP=str(temp), PYTHONDONTWRITEBYTECODE='1', FTLPU_SESSION_PROGRESS='1')
    return environment


def commands(a, model, out, work):
    """Build explicit argument arrays; no shell interpolation or machine paths."""
    python = [sys.executable, '-B']
    compiler = str(executable(a.build_dir, a.config, 'compile'))
    opt = str(executable(a.build_dir, a.config, 'opt'))
    trace = out / 'runtime.pipeline.csv'
    phases = []
    if needs_checkpoint(model, a.suite) and a.download:
        checkpoint = checkpoint_directory(a, model)
        if not all((checkpoint / f).is_file() for f in ('config.json', 'model.safetensors', 'provenance.json')):
            phases.append(('download', python + [str(ROOT/'compiler/tools/download_official_dense_layer.py'),
                '--model', model, '--output-dir', str(checkpoint)]))
    if model == 'glm4_9b' and a.suite in ATTENTION_SUITES:
        common = ['--build-dir', str(a.build_dir), '--target-config', str(a.target_config)]
        if a.suite == 'attention-prefill':
            fixture = getattr(a, 'fixture', None) or ROOT/'results/glm4_9b_prefill_attention_comparison/projections/fixture.npz'
            phases.append(('attention', python + [str(ROOT/'compiler/tests/glm4_prefill_attention_test.py'),
                *common, '--output-dir', str(out), '--fixture', str(fixture)]))
        else:
            fixture = getattr(a, 'fixture', None) or ROOT/'results/glm4_9b_decoder_layer_decode_flash'
            phases.append(('attention', python + [str(ROOT/'compiler/tests/glm4_attention_comparison_test.py'),
                *common, '--checkpoint', str(checkpoint_directory(a, model)), '--flash-results', str(fixture),
                '--output-dir', str(out/'dense'), '--executed-flash-results', str(out/'flash'),
                '--batches', *map(str, getattr(a, 'batches', [1, 32]))]))
    elif model == 'glm4_9b' and a.suite == 'decode':
        package = work/'golden'
        phases.append(('import', python + [str(ROOT/'compiler/tools/import_hf_decoder_layer.py'),
            '--model-dir', str(checkpoint_directory(a, model)), '--output-dir', str(package), '--seq-len', '32']))
        phases.append(('decode', python + [str(ROOT/'compiler/tests/glm4_decode_test.py'),
            '--checkpoint', str(checkpoint_directory(a, model)), '--imported', str(package),
            '--build-dir', str(a.build_dir), '--target-config', str(a.target_config), '--output-dir', str(out),
            '--batches', *map(str, getattr(a, 'batches', [1, 32])), '--past-len', '32',
            '--attention-strategy', getattr(a, 'attention_strategy', 'dense')]))
    elif model == 'qwen3_5_0_8b':
        package = work / 'golden'
        if needs_checkpoint(model, a.suite):
            phases.append(('import', python + [str(ROOT/'compiler/tools/import_hf_qwen3_5_layer.py'),
                '--model-dir', str(checkpoint_directory(a, model)), '--output-dir', str(package), '--seq-len', '32']))
        command = python + [str(ROOT/'compiler/tests/qwen3_5_resident_decoder_layer_test.py'),
            '--opt', opt, '--compile', compiler, '--runner', str(executable(a.build_dir,a.config,'stage')),
            '--target-config', str(a.target_config), '--output-dir', str(out),
            '--sxm-architecture', getattr(a, 'sxm_architecture', 'fifo')]
        if needs_checkpoint(model, a.suite): command += ['--package', str(package)]
        if a.suite == 'compile': command += ['--compile-only']
        elif not a.no_pipeline: command += ['--pipeline-csv', str(trace)]
        phases.append(('resident', command))
    elif model.startswith('qwen'):
        source = ROOT/'compiler/examples'/('qwen2_5_1_5b_decoder_layer' if model.startswith('qwen2') else 'qwen3_0_6b_decoder_layer')/'decoder_layer_seq32.kernel.mlir'
        if a.suite == 'decode':
            phases.append(('decode', python + [str(ROOT/'compiler/tests/qwen2_5_1_5b_decode_cmodel_test.py'),
                '--opt',opt,'--compile',compiler,'--runtime-test',str(executable(a.build_dir,a.config,'decode')),
                '--icu-export',str(executable(a.build_dir,a.config,'export')), '--input',str(source),
                '--target-config',str(a.target_config),'--output-dir',str(out),
                '--sxm-architecture',getattr(a,'sxm_architecture','fifo')]))
        else:
            sxm = ['--sxm-architecture',getattr(a,'sxm_architecture','fifo')] if model.startswith('qwen2') else []
            phases.append(('compile', [compiler, '--input',str(source),
                '--output',str(out/'decoder_layer.ftlpu'),'--target-config',str(a.target_config),
                '--weight-bank','1','--kv-cache-capacity','256',
                '--icu-compression','raw-macro',
                '--mxm-execution','ws','--ffn-schedule','fused','--attention-schedule','tail',
                *sxm,
                '--projection-rope-overlap',a.projection_rope_overlap]))
            if a.suite != 'compile':
                if model.startswith('qwen2'):
                    phases.append(('fixture',python+[str(ROOT/'compiler/tests/qwen2_5_1_5b_prefill_cmodel_fixture.py'),
                        '--output-dir',str(out/'fixture')]))
                    phases.append(('cmodel',[str(executable(a.build_dir,a.config,'decode')),
                        str(out/'decoder_layer.ftlpu'),str(out/'fixture')]))
                else:
                    phases.append(('cmodel', [str(executable(a.build_dir,a.config,'qwen3')),
                                              str(out/'decoder_layer.ftlpu')]))
    elif a.suite == 'official' or model == 'glm4_9b':
        # Pass exact paths so checkpoint directory names need not match model IDs.
        checkpoint = checkpoint_directory(a,model)
        phases.append(('official', python + [str(ROOT/'compiler/tools/run_official_dense_acceptance.py'),
            '--models',model,'--model-dir',str(checkpoint),'--work',str(work.parent),
            '--result-dir',str(out),'--compiler',compiler,'--runtime',str(executable(a.build_dir,a.config,'dense')),
            '--target',str(a.target_config),'--jobs','1']))
        if a.no_pipeline: phases[-1][1].append('--no-pipeline')
    elif a.suite == 'compile':
        phases.append(('compile', python + [str(ROOT/'compiler/tools/compile_dense_decoder_case.py'),
            '--model',model,'--compiler',compiler,'--target-config',str(a.target_config), '--output',str(out/'decoder.ftlpu')]))
    else:
        phases.append(('synthetic', python + [str(ROOT/'compiler/tools/run_dense_decoder_smoke.py'),
            '--model',model,'--component','both','--qk-pattern','nonzero', '--compiler',compiler,
            '--runtime-test',str(executable(a.build_dir,a.config,'dense')),'--target-config',str(a.target_config),
            '--work-dir',str(work.parent),'--results-dir',str(out.parent),'--case-result-dir',str(out)]))
    return phases


def execute(command, log, environment):
    print('  ' + subprocess.list2cmdline(command), flush=True)
    with log.open('w', encoding='utf-8') as stream:
        with subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace') as process:
            for line in process.stdout:
                stream.write(line); stream.flush()
                print(line, end='', flush=True)
            return process.wait()


def digest(path):
    with path.open('rb') as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4*1024*1024), b''): result.update(chunk)
    return result.hexdigest()


def validate_checkpoint(a, model):
    from download_official_dense_layer import OFFICIAL_REPOS, EXTRA_OFFICIAL_REPOS
    directory = checkpoint_directory(a, model)
    provenance = json.loads((directory/'provenance.json').read_text(encoding='utf-8'))
    expected_repo = (OFFICIAL_REPOS | EXTRA_OFFICIAL_REPOS)[model]
    if (provenance.get('repo') != expected_repo or provenance.get('layer') != 0
            or provenance.get('embedding_token_ids', [])[:32] != list(range(32))
            or provenance.get('subset_sha256') != digest(directory/'model.safetensors')
            or provenance.get('config_sha256') != digest(directory/'config.json')):
        raise ValueError(f'{model}: official checkpoint provenance/config/subset mismatch at {directory}')
    return provenance


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.part')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4: raise
            time.sleep(0.1)


def collect_graph_cases(a, out, since=0):
    """Only accept the requested fresh cases, including runtime artifacts."""
    if a.suite == 'attention-prefill':
        paths = [out/strategy for strategy in ('dense', 'flash')]
    elif a.suite == 'attention-decode':
        paths = [out/strategy/f'batch{b}' for strategy in ('dense', 'flash') for b in a.batches]
    else:
        paths = [out/f'batch{b}' for b in a.batches]
    cases = []
    for directory in paths:
        record = json.loads(evidence.checked_file(directory/'result.json', since).read_text())
        if record.get('status') != 'passed':
            raise RuntimeError(f'numerical case failed: {directory}')
        if a.suite in ATTENTION_SUITES:
            runtime = directory if a.suite == 'attention-prefill' else directory/'attention'
            policy = json.loads(evidence.checked_file(runtime/'output_contract.json', since).read_text())
            if policy['status'] != 'executed' or policy['external_output_indices'] != (
                    [] if a.suite == 'attention-prefill' else [1, 2]):
                raise RuntimeError(f'required output contract was not executed: {runtime}')
            required = [runtime, runtime/'diagnostic']
            phase = record['phase']
            metrics = record['context_metrics']
        else:
            required = [directory/name for name in ('projections', 'attention', 'tail')]
            phase, metrics = None, record['metrics']
        for runtime in required:
            for name in ('runtime.pipeline.csv', 'actual.runtime.ftlpu', 'icu_programs/index.csv'):
                if not (runtime/name).is_file():
                    raise RuntimeError(f'missing actual execution artifact: {runtime/name}')
            evidence.trace(runtime/'runtime.pipeline.csv', since)
            evidence.checked_file(runtime/'actual.runtime.ftlpu', since)
            evidence.icu(runtime/'icu_programs/index.csv', since)
        if a.suite in ('decode', 'attention-decode'):
            key = 'cache_append_metrics' if a.suite == 'attention-decode' else 'new_cache_errors'
            for name in ('key', 'value'):
                evidence.require(evidence.measured(record.get(key, {}).get(name)), f'missing {name} append evidence')
            if a.suite == 'attention-decode':
                evidence.require(record.get('historical_kv_bit_exact') is True, 'unverified KV prefix')
            else:
                evidence.require(all(evidence.measured(record.get('cache_errors', {}).get(name))
                                     for name in ('key','value')), 'unverified full KV')
        cases.append(dict(directory=str(directory.relative_to(out)), metrics=metrics, phase=phase,
            runtime_cycles=record.get('runtime_cycles'),
            pipeline_csv=[str((r/'runtime.pipeline.csv').relative_to(out)) for r in required],
            icu_programs=[str((r/'icu_programs').relative_to(out)) for r in required]))
    return cases


def run_case(a, model):
    out = result_directory(a, model).resolve()
    work = ((a.output_root/'_work'/model/a.suite) if a.output_root else ROOT/'tmp/model_tests'/model).resolve()
    plan = commands(a, model, out, work)
    if a.dry_run:
        print(f'[{model}/{a.suite}] {case_scope(model,a.suite)}\n  results: {out}')
        print('  output contract: '+json.dumps(output_contract(model, a.suite), ensure_ascii=False))
        for phase, command in plan: print(f'  [{phase}] '+subprocess.list2cmdline(command))
        return dict(model=model,suite=a.suite,status='planned',results=str(out))
    out.mkdir(parents=True,exist_ok=True); work.mkdir(parents=True,exist_ok=True)
    temp = work/'_temp' if a.output_root else ROOT/'tmp/model_tests/_temp'
    temp.mkdir(parents=True,exist_ok=True)
    env = clean_environment(temp)
    if model == 'qwen2_5_1_5b':
        env['FTLPU_QWEN_SXM_ARCHITECTURE'] = getattr(a, 'sxm_architecture', 'fifo')
        env['FTLPU_QWEN_KV_DUMP_DIR'] = str(out/'kv')
    official = needs_checkpoint(model,a.suite)
    report = dict(model=model,suite=a.suite,status='running',scope=case_scope(model,a.suite),
        weights='device_projection_fixture_w8a16' if a.suite in ATTENTION_SUITES else
                ('official_w8a16' if official else ('synthetic_mini' if model=='qwen3_5_0_8b' else 'synthetic_full_shape')),
        runtime_attempted=False,runtime_executed=False,numeric_passed=False,started_at=datetime.now(timezone.utc).isoformat(),
        target_config=str(a.target_config),target_sha256=digest(a.target_config),phases=[],artifacts={},results=str(out),
        output_contract=output_contract(model, a.suite),
        sxm_architecture=getattr(a, 'sxm_architecture', 'fifo') if model in ('qwen2_5_1_5b','qwen3_5_0_8b') else None,
        entry_sha256=digest(Path(__file__)),
        output_contract_helper_sha256=digest(Path(__file__).resolve().parents[1]/'compiler/tools/model_test_outputs.py'))
    report['checks'] = dict(numeric='pending', state='pending', pipeline='pending',
                            icu='pending', performance='not_evaluated')
    path = out/'runner.json'; write_json(path,report)
    since = path.stat().st_mtime_ns
    write_json(out/'output_contract.json', report['output_contract'])
    for filename in ('runtime.pipeline.csv','pipeline.csv','pipeline.html','linked.ftlpu',
                     'decoder.linked.ftlpu','resident.runtime.ftlpu','summary.json','result.json','run.json',
                     'decoder_layer.stream.mlir','decoder_layer.schedule.mlir','decoder_layer.command.mlir'):
        (out/filename).unlink(missing_ok=True)
    # Snapshot counts can shrink after scheduling changes; never export leftover
    # images from an older run alongside the current runtime's instruction image.
    for name in ('pre_execution_programs','pre_execution'):
        for image in (out/name).glob('*.ftlpu'):
            image.unlink()
    for image in (out/'icu_programs').glob('*.icu.csv'):
        image.unlink()
    for name in ('index.csv','README.md'):
        (out/'icu_programs'/name).unlink(missing_ok=True)
    if not a.no_pipeline:
        trace = str(out/'runtime.pipeline.csv')
        env.update(FTLPU_DENSE_PIPELINE_CSV=trace, FTLPU_QWEN_PIPELINE_CSV=trace, FTLPU_QWEN_C2C_PIPELINE_CSV=trace,
                   FTLPU_QWEN_C2C_LINKED_BINARY=str(out/'linked.ftlpu'),
                   FTLPU_QWEN_C2C_PRE_EXECUTION_DIR=str(out/'pre_execution_programs'))
    try:
        for phase, command in plan:
            print(f'[{model}/{a.suite}: {phase}]',flush=True)
            if official and phase in ('import','official','attention'):
                report['checkpoint_provenance'] = validate_checkpoint(a,model)
            if phase in ('cmodel','decode','synthetic','official','resident','attention') and a.suite != 'compile':
                report['runtime_attempted'] = True
            start = time.monotonic(); code = execute(command,out/(phase+'.runner.log'),env)
            report['phases'].append(dict(phase=phase,command=command,returncode=code,wall_seconds=time.monotonic()-start))
            write_json(path,report)
            if code:
                message = (out/(phase+'.runner.log')).read_text(encoding='utf-8')
                if phase=='download' and a.allow_gated_skip and model=='llama3_2_1b' and 'GatedRepo' in message:
                    report.update(status='skipped_access',reason='Official repository access unavailable; explicitly allowed gated skip')
                    break
                backend_error = ''
                for name in ('result.json','summary.json'):
                    native = out/name
                    if native.is_file():
                        try:
                            detail = json.loads(native.read_text(encoding='utf-8')).get('error')
                            if detail: backend_error = ' '+str(detail)
                        except (ValueError,OSError):
                            pass
                hint = ' Rebuild the selected build directory with --build.' if 'unsupported FTLPU binary version' in message else ''
                raise RuntimeError(f'{phase} exited {code}; see {out/(phase+".runner.log")}.{backend_error}{hint}')
        else:
            log = out/'cmodel.runner.log'
            if log.is_file() and log.stat().st_mtime_ns >= since:
                report['metrics'] = evidence.log_metrics(log.read_text(encoding='utf-8'))
            for native_name in ('summary.json','result.json'):
                native = out/native_name
                if native.is_file():
                    value=json.loads(evidence.checked_file(native, since).read_text(encoding='utf-8'))
                    report['native_report']=native_name
                    # Preserve the harness's scope, precision, limits, states
                    # and provenance instead of replacing its metric family
                    # with an empty legacy max_abs_errors fallback.
                    report.setdefault('native_reports',{})[native_name]=value
                    families={key:value[key] for key in ('hardware_vs_quantized_reference',
                        'max_abs_errors','metrics','context_metrics','end_to_end_context_metrics',
                        'state_metrics','local_metrics') if key in value}
                    if families:
                        report.setdefault('native_metric_families',{})[native_name]=families
                        report['metrics']=next(iter(families.values()))
                    if value.get('status')!='passed': raise RuntimeError(f'{native_name} did not report numerical success')
            graph = model == 'glm4_9b' and (a.suite in ATTENTION_SUITES or a.suite == 'decode')
            checks = report['checks']
            if graph:
                report['cases'] = collect_graph_cases(a, out, since)
                report['artifacts']['case_directories'] = [c['directory'] for c in report['cases']]
                checks.update(pipeline='passed', icu='passed')
            if a.suite == 'compile':
                report['status'] = 'compiled'
            else:
                state = evidence.validate_output(report, out, since)
                report['runtime_executed'] = True
                checks.update(numeric='passed', state='passed' if state else 'missing')
                if a.suite == 'attention-prefill':
                    checks['state'] = 'not_required'
                report['numeric_passed'] = state
                report['status'] = 'numeric_only' if a.no_pipeline and not graph else 'passed'
            if not graph and not a.no_pipeline and a.suite!='compile':
                trace=out/('pipeline.csv' if a.suite=='decode' else 'runtime.pipeline.csv')
                if not trace.is_file(): raise RuntimeError('Runtime succeeded but requested pipeline CSV is missing')
                evidence.trace(trace, since)
                checks['pipeline'] = 'passed'
                from run_dense_pipelines import embedded_viewer
                if not (out/'pipeline.html').is_file():
                    embedded_viewer(ROOT/'tools/pipeline_viewer',trace,out/'pipeline.html',CATALOG[model]['label'])
                report['artifacts'].update(pipeline_csv=trace.name,pipeline_html='pipeline.html')
                linked = next((p for p in (out/'linked.ftlpu',out/'decoder.linked.ftlpu',out/'resident.runtime.ftlpu') if p.is_file()),None)
                evidence.require(linked, 'missing executed linked program')
                if linked:
                    evidence.checked_file(linked, since)
                    export=[str(executable(a.build_dir,a.config,'export')),str(linked),str(out/'icu_programs'),
                            '--compute-imem-segments']
                    pre_execution = next((p for p in (out/'pre_execution_programs',out/'pre_execution',out/'resident.pre_execution') if p.is_dir()),None)
                    if pre_execution: export+=['--pre-execution-dir',str(pre_execution)]
                    start = time.monotonic()
                    code = execute(export,out/'icu_export.runner.log',env)
                    report['phases'].append(dict(phase='icu_export',command=export,returncode=code,
                        wall_seconds=time.monotonic()-start))
                    if code: raise RuntimeError(f'Actual ICU program export exited {code}; see icu_export.runner.log')
                    report['active_programs'] = evidence.icu(out/'icu_programs/index.csv', since)
                    checks['icu'] = 'passed'
                    report['artifacts'].update(linked_program=linked.name,icu_programs='icu_programs')
            if checks['state'] == 'missing':
                raise evidence.MissingEvidence('hidden compared, required persistent state evidence missing')
    except evidence.MissingEvidence as error:
        report.update(status='incomplete',error=str(error))
        report = evidence.finite_json(report)
    except Exception as error:
        report.update(status='failed',error=str(error))
    report['finished_at']=datetime.now(timezone.utc).isoformat(); write_json(path,report)
    print(f'[{model}/{a.suite}] {report["status"]}: {out}',flush=True)
    if report['status'] in ('failed','incomplete'): print('ERROR: '+report['error'],file=sys.stderr,flush=True)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action',choices=('list','doctor','run'))
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument('--model',nargs='+',help='Model IDs from list; default qwen2_5_1_5b')
    selection.add_argument('--all',action='store_true',help='Select all models supporting this suite')
    parser.add_argument('--suite',choices=('prefill','decode','official','smoke','compile',*ATTENTION_SUITES),default='prefill')
    parser.add_argument('--batches',type=int,nargs='+',choices=(1,32),default=[1,32],help='GLM decode; past_len=32, one new token per request')
    parser.add_argument('--attention-strategy',choices=('dense','flash'),default='dense',help='GLM full decoder decode strategy; attention comparison always runs both')
    parser.add_argument('--fixture',type=Path,help='Attention-only: verified prefill fixture.npz or decode fixture root')
    parser.add_argument('--build-dir',type=Path,default=default_build())
    parser.add_argument('--config',default='Release')
    parser.add_argument('--target-config',type=Path)
    parser.add_argument('--sxm-architecture',choices=('fifo',), default='fifo',
                        help='Match Qwen2.5/Qwen3.5 compiler layout and CModel SXM mode')
    parser.add_argument('--projection-rope-overlap', choices=('off', 'on'), default='off',
                        help='Qwen prefill/compile scheduling; fixed-port chain VXM baseline uses off')
    parser.add_argument('--output-root',type=Path,help='Override results as ROOT/model/suite')
    parser.add_argument('--checkpoint-root',type=Path,default=ROOT/'models/official_dense')
    parser.add_argument('--checkpoint',type=Path,help='Verified raw checkpoint directory for one model')
    parser.add_argument('--download',action='store_true',help='Download missing official layer subsets; reuse existing pinned checkpoint')
    parser.add_argument('--allow-gated-skip',action='store_true',help='Allow Llama download GatedRepo errors to be recorded as skipped')
    parser.add_argument('--no-pipeline',action='store_true',help='Disable optional trace/export; numerical validation stays enabled')
    parser.add_argument('--dry-run',action='store_true',help='Print commands without building, downloading or writing results')
    parser.add_argument('--build',action='store_true',help='Build required targets in an already configured build directory')
    a=parser.parse_args(argv)
    if a.action=='list':
        for name,spec in CATALOG.items(): print(f'{name:22} {",".join(spec["suites"]) or "UNSUPPORTED":32} {spec["scope"]}')
        print('prefill/official/decode are layer-level numerical tests; compile never executes CModel.\nsmoke is the synthetic mini Qwen3.5 linear-attention test. No whole-model generation claim.')
        return 0
    a.build_dir=a.build_dir.resolve()
    cache=read_cache(a.build_dir)
    a.target_config=(a.target_config or Path(cache.get('FTLPU_HARDWARE_CONFIG',str(ROOT.parent/'FTLPU-CMODEL/config/ftlpu-lpu32.json')))).resolve()
    for name in ('output_root','checkpoint_root','checkpoint','fixture'):
        if getattr(a,name): setattr(a,name,getattr(a,name).resolve())
    try:
        models=selected_models(a)
        if a.action=='run' and a.dry_run:
            for model in models: run_case(a,model)
            return 0
        if a.build and a.action=='run':
            if not cache: raise ValueError('--build needs CMakeCache.txt; configure CMake first (see README)')
            targets=sorted({BUILD_TARGETS[key] for model in models for key in tool_keys(model,a.suite,not a.no_pipeline)})
            subprocess.run(['cmake','--build',str(a.build_dir),'--config',a.config,'--target',*targets],cwd=ROOT,check=True)
        issues=check_environment(a,models)
        print(f'Python: {sys.executable}\nBuild: {a.build_dir}\nTarget: {a.target_config}')
        if issues:
            for issue in issues: print('ERROR: '+issue,file=sys.stderr)
            return 2
        if a.action=='doctor':
            print('Environment ready. Numerical model execution has not been performed.')
            return 0
        reports=[run_case(a,model) for model in models]
        summary=a.output_root or ROOT/'results/model_tests'
        summary.mkdir(parents=True,exist_ok=True)
        write_json(summary/'last_run.json',dict(cases=reports,passed=sum(r['status']=='passed' for r in reports),
            failed=sum(r['status']=='failed' for r in reports),skipped=sum(r['status']=='skipped_access' for r in reports),
            incomplete=sum(r['status']=='incomplete' for r in reports),
            numeric_only=sum(r['status']=='numeric_only' for r in reports),
            compiled=sum(r['status']=='compiled' for r in reports)))
        return 1 if any(r['status'] in ('failed','incomplete') for r in reports) else 0
    except (ValueError,OSError,subprocess.CalledProcessError) as error:
        print('ERROR: '+str(error),file=sys.stderr); return 2


if __name__=='__main__':
    raise SystemExit(main())
