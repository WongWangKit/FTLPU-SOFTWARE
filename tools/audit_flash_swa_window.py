"""Freeze and validate standalone SWA window results (not full attention)."""
import hashlib,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'compiler/tests'),str(root/'compiler/tools')]
from deepseek_v41_attention_input_test import check_icu_export
from import_hf_decoder_layer import read_bf16
import numpy as np

d=root/'results/deepseek_v41_flash_swa_window';build=d/'toolchain'
target=root/'results/deepseek_v41_flash_layer0_attention_mhc_prefill/target_config.json'
config=json.loads(target.read_text());digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
reports={}
for t in (128,160):
    r=d/f'seq{t}';s=json.loads((r/'summary.json').read_text())
    assert s['status']=='passed' and s['heads']==2 and s['sequence']==t
    assert s['runtime']['host_operations']==0
    export=check_icu_export(r/'runtime_icu_programs');caps={}
    for name,item in export['physical_images'].items():
        resource=name.split('_')[0]
        assert item['physical_words']<=config['icu'][resource+'_imem_depth']
        caps[resource]=max(caps.get(resource,0),item['physical_words'])
    files=[r/'kernel.mlir',r/'program.ftlpu',r/'inputs.txt',target,
        build/'compiler/ftlpu-compile.exe',build/'runtime/compiled_stage_file_runner.exe',build/'runtime/ftlpu_icu_program_export.exe']
    files += [Path(x) for x in (r/'inputs.txt').read_text().splitlines() if x]
    command=s['command']
    ref=Path(command[command.index('--reference-dir')+1]).resolve()
    sink=Path(command[command.index('--sink-file')+1]).resolve()
    files += [ref/'q_rope_out.expected.npy',ref/'kv_rope_out.expected.npy',sink]
    report=dict(status='passed',scope=s['scope'],sequence=t,query_heads=2,kv_heads=1,head_dim=512,
        precision='BF16 Q/KV; FP32 attention arithmetic; BF16 output; real FP32 sink',
        metrics=s['metrics'],boundary_metrics=s['boundary_metrics'],
        timing_ms={k:v/(config['external_memory']['lpu_clock_mhz']*1000) for k,v in s['timing'].items()},
        physical_imem_max_words=caps,files=[dict(path=str(p),sha256=digest(p)) for p in files],
        output_sha256=digest(r/'actual.0.bin'),runtime_pipeline=str(r/'runtime.pipeline.csv'),
        runtime_icu_index=str(r/'runtime_icu_programs/index.csv'),
        limitation='Correctness-first per-query windows; not optimized chunked prefill, not 64-head continuous mHC attention, no KV writeback. Instruction-image DMA not timed.')
    (r/'delivery_validation.json').write_text(json.dumps(report,indent=2)+'\n');reports[str(t)]=report
    replay=dict(scope=s['scope'],runner=str(build/'runtime/compiled_stage_file_runner.exe'),
        exporter=str(build/'runtime/ftlpu_icu_program_export.exe'),files=report['files'],
        outputs=[dict(name='swa',path=str(r/'actual.0.bin'),sha256=report['output_sha256'])])
    (r/'replay_manifest.json').write_text(json.dumps(replay,indent=2)+'\n')
x=read_bf16(d/'seq128/actual.0.bin',(128,2,512));y=read_bf16(d/'seq160/actual.0.bin',(160,2,512))
assert np.array_equal(x,y[:128]),'future tokens must not change the prefix'
summary=dict(status='passed',prefix_128_bit_identical=True,results=reports)
(d/'validation.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({t:{k:r[k] for k in ('metrics','timing_ms','physical_imem_max_words')} for t,r in reports.items()},indent=2))
