"""Offline regression tests for orchestration, failure handling and coverage labels."""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'run_model_tests.py'
spec = importlib.util.spec_from_file_location('model_tests', SCRIPT)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class EntryPointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.target = self.root / 'hardware.json'
        self.target.write_text('{"clock":500,"sxm":{"transpose_architecture":"fifo"}}', encoding='utf-8')
        self.args = SimpleNamespace(all=False, model=None, suite='prefill',
            build_dir=self.root/'build with spaces', config='Release',
            target_config=self.target, output_root=self.root/'results',
            checkpoint_root=self.root/'checkpoints', checkpoint=None,
            download=False, allow_gated_skip=False, no_pipeline=True, dry_run=False,
            projection_rope_overlap='on')
        self.root_patch = patch.object(entry, 'ROOT', self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def test_unsupported_models_cannot_be_run_or_selected_in_batch(self):
        self.args.model = ['deepseek_native']
        with self.assertRaisesRegex(ValueError, 'does not support'):
            entry.selected_models(self.args)
        self.args.all = True
        self.assertNotIn('deepseek_native', entry.selected_models(self.args))
        self.assertNotIn('glm5_native', entry.selected_models(self.args))

    def test_exact_checkpoint_cannot_be_applied_to_multiple_models(self):
        self.args.all = True
        self.args.checkpoint = self.root/'one checkpoint'
        with self.assertRaisesRegex(ValueError, 'one model'):
            entry.selected_models(self.args)

    def test_exact_official_checkpoint_and_output_do_not_depend_on_directory_name(self):
        self.args.suite = 'official'
        self.args.checkpoint = self.root/'my locally verified weights'
        self.args.no_pipeline = True
        out = entry.result_directory(self.args, 'glm_edge_1_5b')
        plan = entry.commands(self.args, 'glm_edge_1_5b', out, self.root/'work')
        command = plan[0][1]
        self.assertEqual(command[command.index('--model-dir')+1], str(self.args.checkpoint))
        self.assertEqual(command[command.index('--result-dir')+1], str(out))
        self.assertIn('--no-pipeline', command)

    def test_qwen25_compile_only_still_compiles_without_runtime(self):
        self.args.suite = 'compile'
        plan = entry.commands(self.args, 'qwen2_5_1_5b', self.root/'out', self.root/'work')
        self.assertEqual([phase for phase, _ in plan], ['compile'])
        self.assertEqual(plan[0][1][0], str(entry.executable(self.args.build_dir,'Release','compile')))
        self.assertEqual(plan[0][1][-1], 'on')
        command = plan[0][1]
        self.assertEqual(command[command.index('--kv-cache-capacity') + 1], '256')
        self.assertEqual(command[command.index('--sxm-architecture') + 1], 'fifo')
        self.assertEqual(entry.tool_keys('qwen2_5_1_5b', 'compile'), {'compile'})

    def test_qwen25_uses_target_sxm_for_prefill_decode_and_evidence(self):
        for architecture in ('mem-buffered', 'fifo'):
            self.target.write_text(json.dumps({'sxm': {'transpose_architecture': architecture}}))
            for suite in ('prefill', 'decode'):
                with self.subTest(architecture=architecture, suite=suite):
                    self.args.suite = suite
                    def stop(command, log, env):
                        log.write_text('mock stop')
                        return 1
                    with patch.object(entry, 'execute', side_effect=stop) as execute, \
                            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        result = entry.run_case(self.args, 'qwen2_5_1_5b')
                    execute.assert_called_once()
                    self.assertEqual(result['sxm_architecture'], architecture)
                    command, _, env = execute.call_args.args
                    self.assertEqual(env['FTLPU_QWEN_SXM_ARCHITECTURE'], architecture)
                    self.assertEqual(env['FTLPU_TRACE_QWEN_FINAL'], '1')
                    self.assertEqual(env['FTLPU_SESSION_BENCHMARK'], '1')
                    self.assertEqual(command[command.index('--target-config') + 1], str(self.target))
                    self.assertIn('qwen2_5_native_cache_test.py', ' '.join(command))
                    self.assertEqual(command[command.index('--suite') + 1], suite)
                    self.assertEqual(command[command.index('--projection-rope-overlap') + 1], 'on')
                    self.assertEqual(command[command.index('--runner') + 1],
                                     str(entry.executable(self.args.build_dir, 'Release', 'stage')))
                    self.assertIn('--no-pipeline', command)
                    self.assertNotIn('--exporter', command)
                    self.assertEqual(entry.tool_keys('qwen2_5_1_5b', suite, False), {'compile', 'stage'})
                    self.assertEqual(entry.tool_keys('qwen2_5_1_5b', suite), {'compile', 'stage', 'export'})

    def decode_cli(self):
        compiler = SCRIPT.parents[1]/'compiler'
        source = compiler/'examples/qwen2_5_1_5b_decoder_layer/decoder_layer_decode1.kernel.mlir'
        spec = importlib.util.spec_from_file_location(
            'decode_test', compiler/'tests/qwen2_5_1_5b_decode_cmodel_test.py')
        decode = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(decode)
        return decode, source

    def test_decode_uses_unmodified_one_token_kernel_and_raw_ws_planning(self):
        decode, source = self.decode_cli()
        for arch in ('fifo', 'mem-buffered'):
            with self.subTest(architecture=arch):
                self.target.write_text(json.dumps({'sxm': {'transpose_architecture': arch}}))
                out = self.root/arch
                args = ['decode', '--input', str(source), '--output-dir', str(out),
                        '--target-config', str(self.target), '--compile', 'compile', '--opt', 'opt',
                        '--compile-only']
                with patch.object(sys, 'argv', args), patch.object(decode, 'run', side_effect=StopIteration) as call:
                    with self.assertRaises(StopIteration):
                        decode.main()
                command = call.call_args.args[0]
                self.assertEqual(Path(command[command.index('--input') + 1]).read_bytes(), source.read_bytes())
                self.assertEqual(command[command.index('--icu-compression') + 1], 'raw-macro')
                self.assertEqual(command[command.index('--decode-current-len') + 1], '1')
                self.assertEqual('--sxm-architecture' in command, arch == 'fifo')

    def test_legacy_decode_runtime_is_only_available_for_is(self):
        decode, source = self.decode_cli()
        args = ['decode', '--input', str(source), '--output-dir', str(self.root/'old'),
                '--target-config', str(self.target), '--compile', 'compile', '--opt', 'opt',
                '--runtime-test', 'runner', '--icu-export', 'export']
        for policy in ('auto', 'ws'):
            with self.subTest(policy=policy), patch.object(sys, 'argv', args+['--mxm-execution', policy]), \
                    contextlib.redirect_stderr(io.StringIO()) as error, patch.object(decode, 'run') as run:
                with self.assertRaises(SystemExit):
                    decode.main()
                self.assertIn('qwen2_5_native_cache_test.py', error.getvalue())
                run.assert_not_called()
        with patch.object(sys, 'argv', args+['--mxm-execution', 'is']), \
                patch.object(decode, 'run', side_effect=StopIteration) as run:
            with self.assertRaises(StopIteration):
                decode.main()
            command = run.call_args.args[0]
            self.assertEqual(command[command.index('--mxm-execution')+1], 'is')

    def test_native_buckets_are_compile_only_without_legacy_executables(self):
        import build_qwen2_5_decode_buckets as buckets
        import select_qwen2_5_decode_bucket as selector
        out = self.root/'buckets'
        args = ['buckets', '--target-config', str(self.target), '--opt', str(self.target),
                '--compile', str(self.target), '--past-lengths', '32', '--output-dir', str(out)]

        def generate(command):
            destination = Path(command[command.index('--output-dir')+1])
            destination.mkdir(parents=True)
            if '--compile-only' in command:
                (destination/'decoder.ftlpu').write_bytes(b'native')

        with patch.object(sys, 'argv', args), patch.object(buckets, 'checked', side_effect=generate) as calls, \
                contextlib.redirect_stdout(io.StringIO()):
            buckets.main()
        command = calls.call_args_list[0].args[0]
        self.assertIn('--compile-only', command)
        self.assertNotIn('--runtime-test', command)
        self.assertNotIn('--icu-export', command)
        manifest = out/'manifest.json'
        self.assertTrue(json.loads(manifest.read_bytes())['compile_only'])
        with patch.object(sys, 'argv', ['select', '--manifest', str(manifest), '--past-len', '32']), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            selector.main()
        self.assertTrue(json.loads(output.getvalue())['compile_only'])

    def test_qwen25_refuses_sxm_override(self):
        self.args.sxm_architecture = 'mem-buffered'
        for suite in ('prefill', 'decode'):
            self.args.suite = suite
            with self.assertRaisesRegex(ValueError, 'differs from target'):
                entry.commands(self.args, 'qwen2_5_1_5b', self.root/'out', self.root/'work')

    def run_native_qwen25(self, suite, *, pipeline=True, change=None):
        self.target.write_text(json.dumps(dict(target=dict(name='test-target'),
                                              sxm=dict(transpose_architecture='mem-buffered'))))
        self.args.suite, self.args.no_pipeline = suite, not pipeline
        decode = suite == 'decode'
        rows = 1 if decode else 32

        def mock_backend(command, log, env):
            folder = log.parent
            log.write_text('mock native execution')
            (folder/'device.ftlpu').write_bytes(suite.encode('ascii'))
            summary = dict(status='passed', suite=suite, execution_epochs=2, host_operations=0,
                           program_sha256=entry.digest(folder/'device.ftlpu'),
                           sxm_architecture='mem-buffered',
                           metrics=dict(values=rows*1536, mismatches=0, max_error=.01, mae=.001, p99=.01),
                           state_metrics={})
            (folder/'result.0.bin').write_bytes(b'\x01' * (rows*1536*2))
            for kind in ('key', 'value'):
                name = f'result.state.kv.{kind}.bin'
                state = b'\x02' * (256*256*2)
                (folder/name).write_bytes(state)
                metrics = dict(values=rows*256, mismatches=0, max_error=.01, mae=.001,
                               native_bit_mismatches=0, tail_nonzero_words=0)
                if decode:
                    (folder/'prefix').mkdir(exist_ok=True)
                    (folder/'prefix'/name).write_bytes(state)
                    metrics['prefix'] = dict(tokens=32, byte_mismatches=0)
                summary['state_metrics'][kind+'_cache'] = metrics
            if pipeline:
                (folder/'result.runtime.ftlpu').write_bytes(b'actual native image')
                (folder/'pipeline.csv').write_text('resource,start,end\nSession.Invocation,0,5\n')
                (folder/'pipeline.html').write_text('viewer fixture')
                for block in range(2):
                    directory = folder/'icu'/str(block)
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory/'index.csv').write_text('file,active\nprogram.csv,1\n')
                    (directory/'program.csv').write_text('# target=test-target\nopcode\nCompute\n')
            if change:
                change(folder, summary)
            (folder/'summary.json').write_text(json.dumps(summary))
            return 0

        with patch.object(entry, 'execute', side_effect=mock_backend) as execute, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = entry.run_case(self.args, 'qwen2_5_1_5b')
        execute.assert_called_once()
        command = execute.call_args.args[0]
        self.assertEqual('--exporter' in command, pipeline)
        self.assertEqual('--no-pipeline' in command, not pipeline)
        return result

    def test_qwen25_native_runtime_evidence(self):
        for suite in ('prefill', 'decode'):
            with self.subTest(suite=suite):
                report = self.run_native_qwen25(suite)
                self.assertEqual(report['status'], 'passed', report.get('error'))
                self.assertEqual(report['active_programs'], 2)
                self.assertEqual(report['artifacts']['pipeline_csv'], 'pipeline.csv')
                for name in ('numeric', 'state', 'pipeline', 'icu'):
                    self.assertEqual(report['checks'][name], 'passed')
        numeric = self.run_native_qwen25('decode', pipeline=False)
        self.assertEqual(numeric['status'], 'numeric_only')
        self.assertTrue(numeric['numeric_passed'])
        self.assertEqual(numeric['checks']['icu'], 'not_requested')

    def test_mem_configuration_reuses_only_complete_native_qwen25_runs(self):
        import run_mem_configuration_tests as mem
        build = self.root/'bin'
        program = build/'compiler/ftlpu-compile'
        program.parent.mkdir(parents=True)
        program.write_bytes(b'compiler')
        prefill = self.root/mem.CASES['Q25-P']
        for case, suite in (('Q25-P', 'prefill'), ('Q25-D', 'decode')):
            report = self.run_native_qwen25(suite)
            out = self.root/mem.CASES[case]
            shutil.copytree(report['results'], out)
            if case == 'Q25-D':
                shutil.copytree(prefill, out/'prefix', dirs_exist_ok=True)
            target = json.loads(self.target.read_bytes())
            target['mem'] = dict(slices_per_hemisphere=32)
            self.target.write_text(json.dumps(target))
            receipt = dict(status='passed', toolchain=str(build.resolve()), target_sha256=mem.sha(self.target),
                           executables={str(program.relative_to(build)): mem.sha(program)})
            (self.root/(case+'.run.json')).write_text(json.dumps(receipt))
            args = ['mem', '--target-config', str(self.target), '--toolchain', str(build),
                    '--slices', '32', '--case', case, '--output-root', str(self.root)]
            with self.subTest(case=case), patch.object(mem, 'acquire_case_lock', return_value=(None, True)), \
                    patch.object(mem.time, 'time', return_value=0), patch.object(sys, 'argv', args), \
                    patch.object(mem.subprocess, 'run', side_effect=StopIteration) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                mem.main()
                run.assert_not_called()
                # A waiting invocation must run again if the selected image was replaced.
                (out/'device.ftlpu').write_bytes(b'changed')
                with self.assertRaises(StopIteration):
                    mem.main()
                (out/'device.ftlpu').write_bytes(suite.encode('ascii'))
        summary = mem.read_receipt(out/'summary.json')
        for name in ('prefix/device.ftlpu', 'prefix/summary.json', 'prefix/icu/1/index.csv',
                     'icu/1/program.csv', 'pipeline.csv', 'result.runtime.ftlpu', 'result.0.bin',
                     'prefix/result.state.kv.value.bin'):
            with self.subTest(incomplete=name):
                file = out/name
                original = file.read_bytes()
                damage = b'' if name == 'result.runtime.ftlpu' else b'bad'
                file.write_bytes(bytes(len(original)) if '.state.kv.' in name else damage)
                self.assertFalse(mem.reusable_qwen25(out, summary, 'decode', target))
                file.write_bytes(original)
        self.assertTrue(mem.reusable_qwen25(out, summary, 'decode', target))

    def test_qwen25_native_rejects_missing_blocks_or_misleading_evidence(self):
        for change in (lambda out, row: (out/'icu/1/index.csv').unlink(),
                       lambda out, row: (out/'prefix/result.state.kv.value.bin').write_bytes(bytes(256*256*2)),
                       lambda out, row: row['state_metrics']['key_cache'].update(values=33*256),
                       lambda out, row: row['state_metrics']['key_cache'].update(mismatches=1),
                       lambda out, row: row['state_metrics']['value_cache'].update(native_bit_mismatches=1),
                       lambda out, row: row['state_metrics']['key_cache'].update(tail_nonzero_words=1),
                       lambda out, row: row['metrics'].update(p99=.51),
                       lambda out, row: row.update(sxm_architecture='fifo'),
                       lambda out, row: row.update(host_operations=1)):
            with self.subTest(change=change):
                report = self.run_native_qwen25('decode', change=change)
                self.assertEqual(report['status'], 'incomplete', report.get('error'))

    def test_hardware_check_passes_configured_timing_to_standalone_generator(self):
        generator = self.root/'cmake/FTLPUHardwareConfig.cmake'
        generator.parent.mkdir()
        generator.touch()
        self.args.build_dir.mkdir()
        for timing, detailed in (('FLAT', 'OFF'), ('BANKED', 'ON')):
            (self.args.build_dir/'CMakeCache.txt').write_text(
                f'CMAKE_COMMAND:FILEPATH=cmake\nFTLPU_CMODEL_DIR:PATH={self.root}\n'
                f'FTLPU_DDR_TIMING:STRING={timing}\nFTLPU_DETAILED_DMA:BOOL={detailed}\n')
            def generate(command, **kwargs):
                self.assertIn('-DFTLPU_DDR_TIMING=' + timing, command)
                self.assertIn('-DFTLPU_DETAILED_DMA=' + detailed, command)
                header = next(c.split('=', 1)[1] for c in command if c.startswith('-DFTLPU_CHECK_HEADER='))
                Path(header).write_text('generated')
                return SimpleNamespace(returncode=0)
            with patch.object(entry.subprocess, 'run', side_effect=generate):
                self.assertEqual(entry.render_hardware_header(self.target, self.args.build_dir), 'generated')

    def test_local_pinned_checkpoint_is_not_redownloaded(self):
        self.args.suite = 'official'
        self.args.download = True
        checkpoint = entry.checkpoint_directory(self.args,'phi4_mini')
        checkpoint.mkdir(parents=True)
        for name in ('config.json','model.safetensors','provenance.json'):
            (checkpoint/name).write_text('{}')
        self.assertEqual(entry.commands(self.args,'phi4_mini',self.root/'out',self.root/'work')[0][0], 'official')

    def test_glm4_prefill_uses_official_checkpoint_whole_layer_path(self):
        self.args.model = ['glm4_9b']
        self.args.output_root = None
        self.assertEqual(entry.selected_models(self.args), ['glm4_9b'])
        self.assertTrue(entry.needs_checkpoint('glm4_9b', 'prefill'))
        out = entry.result_directory(self.args, 'glm4_9b')
        self.assertEqual(out, self.root/'results/glm4_9b_decoder_layer_prefill')
        plan = entry.commands(self.args, 'glm4_9b', out, self.root/'work')
        self.assertEqual([phase for phase, _ in plan], ['official'])
        self.assertIn('run_official_dense_acceptance.py', ' '.join(plan[0][1]))
        self.assertIn('--model-dir', plan[0][1])

    def test_bypass_and_hardware_override_flags_are_removed(self):
        with patch.dict(os.environ, {'FTLPU_SKIP_QWEN_NUMERIC_CHECK':'1',
                'FTLPU_SESSION_LINK_ONLY':'1','FTLPU_DDR_BANDWIDTH_MBPS':'7',
                'FTLPU_QWEN_STOP_AFTER_RMS2':'1','HF_TOKEN':'test credential'}):
            env = entry.clean_environment(self.root/'temp')
        self.assertNotIn('FTLPU_SKIP_QWEN_NUMERIC_CHECK',env)
        self.assertNotIn('FTLPU_SESSION_LINK_ONLY',env)
        self.assertNotIn('FTLPU_DDR_BANDWIDTH_MBPS',env)
        self.assertNotIn('FTLPU_QWEN_STOP_AFTER_RMS2',env)
        self.assertEqual(env['HF_TOKEN'],'test credential')

    def test_doctor_rejects_target_different_from_runtime_build(self):
        header = self.args.build_dir/'generated/include/ftlpu/core/hardware_config.hpp'
        header.parent.mkdir(parents=True)
        header.write_text('inline constexpr std::size_t kMemSlicesPerHemisphere = 52;\n')
        # The cached JSON may already have been edited in place. The build's
        # generated physical contract must still reject the old 52-slice run.
        self.target.write_text('{"mem":{"slices_per_hemisphere":48}}')
        (self.args.build_dir/'CMakeCache.txt').write_text('FTLPU_HARDWARE_CONFIG:FILEPATH='+str(self.target))
        requested = 'inline constexpr std::size_t kMemSlicesPerHemisphere = 48;\n'
        with patch.object(entry, 'render_hardware_header', return_value=requested):
            issues = entry.check_environment(self.args,['qwen2_5_1_5b'],check_binaries=False)
        self.assertTrue(any('build=52, requested=48' in issue for issue in issues), issues)

    def test_header_replays_only_supported_ddr_timing_modes(self):
        build = self.args.build_dir
        build.mkdir(exist_ok=True)
        generator = self.root/'cmake/FTLPUHardwareConfig.cmake'
        generator.parent.mkdir(exist_ok=True)
        generator.touch()
        cache = build/'CMakeCache.txt'
        base = f'FTLPU_CMODEL_DIR:PATH={self.root}\nCMAKE_COMMAND:FILEPATH=cmake\n'

        def invoke(argv, **kwargs):
            flag, = [x for x in argv if x.startswith('-DFTLPU_CHECK_HEADER=')]
            options = [x for x in argv if x.startswith('-DFTLPU_DDR_TIMING=')]
            Path(flag.split('=', 1)[1]).write_text(' '.join(options))
            return entry.subprocess.CompletedProcess(argv, 0)

        with patch.object(entry.subprocess, 'run', side_effect=invoke):
            for mode in ('AUTO', 'BANKED', 'FLAT', None):
                cache.write_text(base + (f'FTLPU_DDR_TIMING:STRING={mode}\n' if mode else ''))
                self.assertEqual(entry.render_hardware_header(self.target, build),
                                 '-DFTLPU_DDR_TIMING='+mode if mode else '')
            cache.write_text(base + 'FTLPU_DDR_TIMING:STRING=UNKNOWN\n')
            with self.assertRaisesRegex(ValueError, 'FTLPU_DDR_TIMING'):
                entry.render_hardware_header(self.target, build)

    def test_doctor_allows_software_layout_changes_with_same_physical_header(self):
        header = self.args.build_dir/'generated/include/ftlpu/core/hardware_config.hpp'
        header.parent.mkdir(parents=True)
        physical = 'inline constexpr std::size_t kMemSlicesPerHemisphere = 48;\n'
        header.write_text(physical)
        self.target.write_text('{"memory":{"automatic_layout":true},"external_memory":{"lpu_clock_mhz":750}}')
        with patch.object(entry, 'render_hardware_header', return_value=physical):
            self.assertEqual(entry.check_runtime_target(self.args,['qwen2_5_1_5b'],check_binaries=False), [])

    def test_doctor_rejects_unverifiable_or_stale_runtime(self):
        binary = entry.executable(self.args.build_dir, self.args.config, 'stage')
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b'old runtime')
        issues = entry.check_runtime_target(self.args,['qwen2_5_1_5b'])
        self.assertTrue(any('Cannot verify built hardware' in issue for issue in issues), issues)
        header = self.args.build_dir/'generated/include/ftlpu/core/hardware_config.hpp'
        header.parent.mkdir(parents=True)
        header.write_text('physical header')
        os.utime(binary, (10, 10)); os.utime(header, (20, 20))
        with patch.object(entry, 'render_hardware_header', return_value='physical header'):
            issues = entry.check_runtime_target(self.args,['qwen2_5_1_5b'])
        self.assertTrue(any('may be stale' in issue for issue in issues), issues)

    def test_frozen_runtime_requires_matching_source_and_copy_hashes(self):
        binary = entry.executable(self.args.build_dir, self.args.config, 'stage')
        binary.parent.mkdir(parents=True)
        source_build = self.root/'original build'
        source = source_build/'runtime'/binary.name
        source.parent.mkdir(parents=True)
        header = source_build/'generated/include/ftlpu/core/hardware_config.hpp'
        header.parent.mkdir(parents=True)
        header.write_text('physical header')
        for path in (source, binary): path.write_bytes(b'matched runtime')
        relative = str(binary.relative_to(self.args.build_dir))
        (self.args.build_dir/'manifest.json').write_text(json.dumps(dict(files={
            relative: dict(source=str(source), sha256=entry.digest(source))})))
        self.assertEqual(entry.runtime_build_evidence(self.args.build_dir, binary), (source_build, source))
        binary.write_bytes(b'other geometry')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            entry.runtime_build_evidence(self.args.build_dir, binary)

    def test_compile_only_can_target_other_geometry_without_runtime(self):
        self.args.suite = 'compile'
        self.assertEqual(entry.check_runtime_target(self.args,['qwen2_5_1_5b']), [])

    def test_official_validation_rejects_changed_config_and_wrong_publisher(self):
        checkpoint = entry.checkpoint_directory(self.args,'qwen3_5_0_8b')
        checkpoint.mkdir(parents=True)
        (checkpoint/'config.json').write_text('{}')
        (checkpoint/'model.safetensors').write_bytes(b'raw official tensor subset')
        provenance = dict(repo='Qwen/Qwen3.5-0.8B',layer=0,embedding_token_ids=list(range(32)),
            subset_sha256=entry.digest(checkpoint/'model.safetensors'),
            config_sha256=entry.digest(checkpoint/'config.json'))
        (checkpoint/'provenance.json').write_text(json.dumps(provenance))
        self.assertEqual(entry.validate_checkpoint(self.args,'qwen3_5_0_8b')['repo'],provenance['repo'])
        (checkpoint/'config.json').write_text('{"hidden_size":64}')
        with self.assertRaisesRegex(ValueError,'mismatch'):
            entry.validate_checkpoint(self.args,'qwen3_5_0_8b')
        (checkpoint/'config.json').write_text('{}')
        provenance['repo'] = 'someone/synthetic-model'
        (checkpoint/'provenance.json').write_text(json.dumps(provenance))
        with self.assertRaisesRegex(ValueError,'mismatch'):
            entry.validate_checkpoint(self.args,'qwen3_5_0_8b')

    def test_real_subprocess_preserves_arguments_and_failure_code(self):
        log = self.root/'subprocess.log'
        argument = 'literal spaces & semicolon; $(must not execute)'
        command = [sys.executable,'-B','-c',
            'import sys; print(sys.argv[1]); raise SystemExit(7)',argument]
        with contextlib.redirect_stdout(io.StringIO()):
            code = entry.execute(command,log,entry.clean_environment(self.root))
        self.assertEqual(code,7)
        self.assertEqual(log.read_text().strip(),argument)

    def run_with_fake_backend(self, phases, execute):
        with patch.object(entry,'commands',return_value=phases), patch.object(entry,'execute',side_effect=execute), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return entry.run_case(self.args,'llama3_2_1b')

    def test_compile_only_never_claims_numerical_success(self):
        self.args.suite = 'compile'
        report = self.run_with_fake_backend([('compile',['fake-compiler'])],lambda *args:0)
        self.assertEqual(report['status'],'compiled')
        self.assertFalse(report['numeric_passed'])
        self.assertFalse(report['runtime_executed'])

    def test_native_metrics_keep_current_fields_scope_precision_and_limits(self):
        for field in ('metrics','context_metrics','hardware_vs_quantized_reference','max_abs_errors'):
            with self.subTest(field=field):
                native=dict(status='passed',scope='attention core only',
                    precision='BF16 operands, FP32 accumulation',limits=dict(relative_l2=.03),
                    state_metrics=dict(key_cache=dict(max_abs=0),value_cache=dict(max_abs=0)),
                    persistent_state='unchanged external KV',**{field:dict(relative_l2=.002)})
                def passed(command,log,env):
                    (log.parent/'summary.json').write_text(json.dumps(native))
                    return 0
                report=self.run_with_fake_backend([('cmodel',['fake-runtime'])],passed)
                self.assertTrue(report['numeric_passed'])
                self.assertEqual(report['metrics'],native[field])
                self.assertEqual(report['native_reports']['summary.json'],native)
                self.assertEqual(report['native_metric_families']['summary.json'][field],native[field])

    def test_two_native_reports_and_state_metrics_are_not_overwritten(self):
        summary=dict(status='passed',metrics=dict(hidden=dict(relative_l2=.002)),
                     state_metrics=dict(kv=dict(bit_mismatches=0)))
        result=dict(status='passed',context_metrics=dict(relative_l2=.003))
        def passed(command,log,env):
            for name,value in [('summary.json',summary),('result.json',result)]:
                (log.parent/name).write_text(json.dumps(value))
            return 0
        report=self.run_with_fake_backend([('cmodel',['fake-runtime'])],passed)
        self.assertEqual(report['native_reports'],{'summary.json':summary,'result.json':result})
        self.assertEqual(report['native_metric_families']['summary.json']['state_metrics'],summary['state_metrics'])

    def test_failed_backend_cannot_reuse_previous_success(self):
        out = entry.result_directory(self.args,'llama3_2_1b')
        out.mkdir(parents=True)
        (out/'summary.json').write_text('{"status":"passed"}')
        (out/'icu_programs').mkdir()
        (out/'icu_programs/old.icu.csv').write_text('stale instructions')
        def fail(command, log, env):
            log.write_text('numerical mismatch')
            return 9
        report = self.run_with_fake_backend([('cmodel',['fake-runtime'])],fail)
        self.assertEqual(report['status'],'failed')
        self.assertFalse(report['numeric_passed'])
        self.assertTrue(report['runtime_attempted'])
        self.assertFalse((out/'summary.json').exists())
        self.assertFalse((out/'icu_programs/old.icu.csv').exists())
        self.assertEqual(json.loads((out/'runner.json').read_text())['status'],'failed')

    def test_gated_skip_requires_explicit_opt_in_and_real_gated_error(self):
        self.args.suite = 'official'
        def gated(command, log, env):
            log.write_text('HTTP 401 GatedRepo')
            return 1
        phases = [('download',['fake-download'])]
        self.assertEqual(self.run_with_fake_backend(phases,gated)['status'],'failed')
        self.args.allow_gated_skip = True
        report = self.run_with_fake_backend(phases,gated)
        self.assertEqual(report['status'],'skipped_access')
        self.assertFalse(report['numeric_passed'])
        def unrelated(command, log, env):
            log.write_text('connection timeout')
            return 1
        self.assertEqual(self.run_with_fake_backend(phases,unrelated)['status'],'failed')

    def test_dry_run_never_writes_downloads_or_executes(self):
        self.args.dry_run = True
        self.args.suite = 'official'
        self.args.download = True
        with patch.object(entry,'execute') as execute, contextlib.redirect_stdout(io.StringIO()):
            report = entry.run_case(self.args,'llama3_2_1b')
        execute.assert_not_called()
        self.assertEqual(report['status'],'planned')
        self.assertFalse(self.args.output_root.exists())
        self.assertFalse(self.args.checkpoint_root.exists())

    def test_requested_missing_pipeline_is_failure(self):
        self.args.no_pipeline = False
        def measured(command, log, env):
            (log.parent/'summary.json').write_text(json.dumps(dict(status='passed',
                metrics=dict(max_error=.001), state_metrics=dict(key_cache=dict(max_abs=0),
                value_cache=dict(max_abs=0)))))
            return 0
        report = self.run_with_fake_backend([('cmodel',['fake-runtime'])],measured)
        self.assertEqual(report['status'],'failed')
        self.assertTrue(report['numeric_passed'])  # Preserve backend success, but fail the requested artifact.
        self.assertIn('pipeline CSV is missing',report['error'])

    def test_empty_execution_is_not_a_numerical_pass(self):
        self.args.no_pipeline = False
        def empty(command, log, env):
            for name in ('runtime.pipeline.csv', 'pipeline.html',log.name):
                (log.parent/name).write_text('')
            return 0
        with patch.object(entry, 'execute', side_effect=empty), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            result = entry.run_case(self.args, 'qwen2_5_1_5b')
        self.assertEqual(result['status'], 'incomplete')
        self.assertFalse(result['numeric_passed'])
        self.assertFalse(result['runtime_executed'])

    def test_missing_state_and_nonfinite_are_not_passes(self):
        for values in ({}, {'max_error':0.0}, {'max_error':float('nan')}):
            def fake(command, log, env):
                (log.parent/'summary.json').write_text(json.dumps(dict(status='passed',metrics=values)))
                return 0
            result = self.run_with_fake_backend([('cmodel',['fake'])], fake)
            self.assertEqual(result['status'],'incomplete')
            self.assertFalse(result['numeric_passed'])
            json.dumps(result,allow_nan=False)

    def test_current_and_prefix_must_be_independent(self):
        hidden='Qwen decoder numerical summary: values=1536 mismatches=0 max_error=.001\n'
        kv=''.join('Qwen decode KV prefix summary: name=layers.0.'+k+' tokens=32 byte_mismatches=0\n'
                   'Qwen KV state summary: name=layers.0.'+k+'.current values=256 mismatches=0 max_error=.01\n'
                   for k in ['key_cache','value_cache'])
        self.assertEqual(len(entry.evidence.qwen_evidence(hidden+kv,True)[1]),2)
        for bad in [kv.replace('byte_mismatches=0','byte_mismatches=1'),
                    kv.replace('tokens=32','tokens=1'),
                    kv.replace('256 mismatches=0','256 mismatches=1'),kv.replace('.current',''),
                    kv.replace('values=256','values=8448'),kv.replace('value_cache','other')]:
            with self.assertRaises(entry.evidence.MissingEvidence):
                entry.evidence.qwen_evidence(hidden+bad,True)

    def test_empty_pipeline_and_missing_icu_never_pass(self):
        self.args.no_pipeline=False
        for stage in ('empty','missing','comment_only','ok'):
            def fake(command,log,env):
                out=log.parent
                if log.name=='icu_export.runner.log':
                    if stage in ('ok','comment_only'):
                        folder=out/'icu_programs'
                        folder.mkdir(exist_ok=True)
                        (folder/'index.csv').write_text('file,active\nmxm.icu.csv,1\n')
                        (folder/'mxm.icu.csv').write_text('# target=fixture\n# resource=mxm\nopcode,cycle\n'
                                                          + ('compute,2\n' if stage=='ok' else ''))
                    return 0
                (out/'summary.json').write_text(json.dumps(dict(status='passed', metrics=dict(max_abs=.01),
                    state_metrics=dict(key_cache=dict(max_abs=.1),value_cache=dict(max_abs=.01)))))
                (out/'linked.ftlpu').write_bytes(b'fixture')
                (out/'runtime.pipeline.csv').write_text('' if stage=='empty' else
                    'start,end,resource,detail\n0,1,MXM.E0.Compute,source=runtime\n')
                (out/'pipeline.html').write_text('fixture')
                return 0
            result=self.run_with_fake_backend([('cmodel',['fake'])],fake)
            self.assertEqual(result['status'],'passed' if stage=='ok' else 'incomplete',result)

    def test_glm_attention_entry_keeps_primary_and_diagnostic_separate(self):
        self.args.suite = 'attention-prefill'
        plan = entry.commands(self.args, 'glm4_9b', self.root/'out', self.root/'work')
        self.assertEqual([p for p, _ in plan], ['attention'])
        self.assertNotIn('--export-context', plan[0][1])
        self.assertEqual(entry.output_contract('glm4_9b', self.args.suite)['external_output_indices'], [])
        self.assertIn('excludes projection', entry.case_scope('glm4_9b', self.args.suite))

    def test_decode_entry_does_not_schedule_batch64_or_drop_cache(self):
        self.args.suite = 'attention-decode'
        self.args.batches = [1,32]
        command = entry.commands(self.args, 'glm4_9b', self.root/'out', self.root/'work')[-1][1]
        self.assertEqual(command[command.index('--batches')+1:], ['1','32'])
        self.assertEqual(entry.output_contract('glm4_9b', self.args.suite)['external_output_indices'], [1,2])
        self.args.suite = 'decode'
        plan = entry.commands(self.args, 'glm4_9b', self.root/'out', self.root/'work')
        self.assertEqual([p for p,_ in plan], ['import','decode'])
        self.assertEqual(entry.output_contract('glm4_9b', 'decode')['handoffs'], ['Q/K/V','context'])

    def test_registered_layers_preserve_states_and_final_hidden(self):
        for model, spec in entry.CATALOG.items():
            if not spec['suites']: continue
            contract = entry.output_contract(model, 'prefill')
            self.assertEqual(contract['result'], ['hidden'])
            self.assertEqual(len(contract['persistent_state']), 2)
            self.assertEqual(contract['diagnostic_intermediates'], [])

    def test_graph_case_success_requires_current_output_contract_and_icu(self):
        self.args.suite = 'attention-prefill'
        out = self.root/'out'
        for strategy in ('dense','flash'):
            directory = out/strategy
            directory.mkdir(parents=True)
            (directory/'result.json').write_text(json.dumps(dict(status='passed',phase={},context_metrics={})))
            (directory/'output_contract.json').write_text(json.dumps(dict(status='executed',external_output_indices=[])))
        with self.assertRaisesRegex(RuntimeError, 'missing actual execution artifact'):
            entry.collect_graph_cases(self.args, out)


if __name__ == '__main__':
    unittest.main()
