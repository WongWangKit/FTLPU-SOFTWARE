"""Audit a terminal-output, continuous long-sequence mHC + SWA run."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'compiler/tests'),
               str(Path(__file__).resolve().parents[1]/'compiler/tools')]
from import_hf_decoder_layer import read_bf16
from deepseek_v41_attention_input_test import metrics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('directory', type=Path)
a = p.parse_args()
d = a.directory.resolve()
read = lambda path: json.loads(path.read_text())
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
s = read(d/'summary.json')
assert s['status'] == 'passed' and s['final_output_only']
assert s['sequence'] in (128, 160) and s['swa']['query_heads'] == 64
assert s['runtime']['host_operations'] == 0
assert list(s['outputs']) == ['mhc_pre_token_columns', 'mhc_expanded_token_columns']
boundaries = (0, 127) if s['sequence'] == 128 else (0, 127, 128, 159)
boundary_metrics = {}
for i, (name, shape) in enumerate(s['outputs'].items()):
    actual = read_bf16(d/f'actual.{i}.bin', tuple(shape))
    expected = np.load(d/(name+'.expected.npy'))
    boundary_metrics[name] = {str(t):metrics(actual[:,t], expected[:,t]) for t in boundaries}
    for value in boundary_metrics[name].values():
        assert value['finite'] and value['relative_l2'] < s['limits']['relative_l2']
        assert value['cosine'] > s['limits']['cosine']
command = s['command']
argument = lambda flag: Path(command[command.index(flag)+1]).resolve()
target = argument('--target-config')
build = argument('--build-dir')
config = read(target)
caps = {}
for name, item in s['icu_export_validation']['physical_images'].items():
    resource = name.split('_')[0]
    assert item['physical_words'] <= config['icu'][resource+'_imem_depth'], name
    caps[resource] = max(caps.get(resource, 0), item['physical_words'])
files = dict(kernel=d/'kernel.mlir', program=d/'program.ftlpu', target=target,
             compiler=build/'compiler/ftlpu-compile.exe',
             runner=build/'runtime/compiled_stage_file_runner.exe',
             exporter=build/'runtime/ftlpu_icu_program_export.exe')
for key, path in files.items():
    assert digest(path) == s['signatures'][key], key
inputs = [Path(x) for x in (d/'inputs.txt').read_text().splitlines() if x]
recorded = [*files.values(), d/'inputs.txt', *inputs]
manifest = dict(scope=s['scope'], runner=str(files['runner']), exporter=str(files['exporter']),
                files=[dict(path=str(x), sha256=digest(x)) for x in recorded],
                outputs=[dict(name=n, path=str(d/f'actual.{i}.bin'),
                              sha256=digest(d/f'actual.{i}.bin')) for i,n in enumerate(s['outputs'])])
(d/'replay_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
report = dict(status='passed', scope=s['scope'], sequence=s['sequence'],
              logical_input_shape=s['input_shape'], logical_output_shape=s['logical_output_shape'],
              outputs=s['outputs'], metrics=s['metrics'], boundary_metrics=boundary_metrics, precision=s['precision'],
              timing_ms={k:v/(config['external_memory']['lpu_clock_mhz']*1000)
                         for k,v in s['timing'].items()},
              physical_imem_max_words=caps, runtime_pipeline=s['runtime_pipeline'],
              runtime_icu_index=s['runtime_icu_index'],
              imem_reload_count=s['runtime'].get('imem_reload_count',0),
              remaining='No FFN or KV cache writeback; initial instruction-image load excluded; segment reload DMA included. '
                        'Intermediate checkpoints validated separately, not exported in this run.')
(d/'delivery_validation.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
