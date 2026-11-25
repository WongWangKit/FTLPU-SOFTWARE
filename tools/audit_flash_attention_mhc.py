"""Validate and record a continuous layer-0 mHC + SWA attention execution."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from audit_flash_mem_transport import audit

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('directory',type=Path);p.add_argument('--baseline',type=Path,required=True)
a=p.parse_args();d=a.directory.resolve();b=a.baseline.resolve()
read=lambda path:json.loads(path.read_text())
digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
s=read(d/'summary.json');old=read(b/'summary.json')
assert s['status']==old['status']=='passed'
assert s['signatures']['target']==old['signatures']['target']
assert len(s['outputs'])==18 and s['runtime']['host_operations']==0
prefix={name:(d/f'actual.{i}.bin').read_bytes()==(b/f'actual.{i}.bin').read_bytes()
        for i,name in enumerate(old['outputs'])}
assert all(prefix.values()),prefix
t=audit(d);(d/'mem_to_mem_audit.json').write_text(json.dumps(t,indent=2)+'\n')
copies=Counter()
for c in t['domains']:copies[c['phase'].split('.')[0]]+=c['payload_read_bytes']
plan=read(d/'graph_plan.json')
assert plan['native_output_archive_copies']==0
assert 'distributed_16' not in (d/'decoder_layer.schedule.mlir').read_text()
command=s['command'];argument=lambda flag:Path(command[command.index(flag)+1]).resolve()
target=d/'target_config.json';build=d/'toolchain';config=read(target)
assert digest(target)==s['signatures']['target']
caps={}
for name,item in s['icu_export_validation']['physical_images'].items():
    resource=name.split('_')[0]
    assert item['physical_words']<=config['icu'][resource+'_imem_depth'],name
    caps[resource]=max(caps.get(resource,0),item['physical_words'])
runner=build/'runtime/compiled_stage_file_runner.exe';exporter=build/'runtime/ftlpu_icu_program_export.exe'
assert digest(runner)==s['signatures']['runner'] and digest(exporter)==s['signatures']['exporter']
files=[d/'program.ftlpu',d/'inputs.txt',runner,exporter,target]+[Path(x) for x in (d/'inputs.txt').read_text().splitlines() if x]
manifest=dict(scope=s['scope'],runner=str(runner),exporter=str(exporter),
    files=[dict(path=str(x),sha256=digest(x)) for x in files],
    outputs=[dict(name=n,path=str(d/f'actual.{i}.bin'),sha256=digest(d/f'actual.{i}.bin')) for i,n in enumerate(s['outputs'])])
(d/'replay_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
report=dict(status='passed',scope=s['scope'],logical_input_shape=[32,4,5120],logical_output_shape=[32,4,5120],
    persistent_state=None,attention_prefix_bit_identical=prefix,mhc=s['mhc'],metrics=s['metrics'],
    timing_ms={k:v/(config['external_memory']['lpu_clock_mhz']*1000) for k,v in s['timing'].items()},
    transport_read_bytes_by_phase=dict(copies),physical_imem_max_words=caps,
    remaining='No FFN, cache writeback or full model. Instruction-image DMA is not timed.',
    runtime_pipeline=s['runtime_pipeline'],runtime_icu_index=s['runtime_icu_index'])
shared_baseline=d/'baseline_before_shared_post'
if shared_baseline.exists():
    before=read(shared_baseline/'summary.json')
    assert before['status']=='passed' and before['outputs']==s['outputs']
    for key in ('target','runner','exporter'):assert before['signatures'][key]==s['signatures'][key]
    for key in ('precision','limits','input_sha256','gamma_sha256'):assert before[key]==s[key]
    for key,value in before['weight_sha256'].items():assert s['weight_sha256'][key]==value
    for i,name in enumerate(s['outputs']):
        assert (d/f'actual.{i}.bin').read_bytes()==(shared_baseline/f'actual.{i}.bin').read_bytes(),name
    assert copies['mhc_expanded']==327680,copies
    assert s['timing']['cold_cycles_through_compute']<=before['timing']['cold_cycles_through_compute']
    report['shared_post_comparison']=dict(status='passed',bit_identical_outputs=18,
        before=before['timing'],after=s['timing'],post_input_read_bytes_before=1310720,
        post_input_read_bytes_after=copies['mhc_expanded'])
(d/'delivery_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k in ('status','timing_ms','transport_read_bytes_by_phase','physical_imem_max_words')},indent=2))
