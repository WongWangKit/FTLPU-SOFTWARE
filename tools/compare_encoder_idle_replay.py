"""Replay the accepted encoder program with identical inputs and verify all device outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from audit_encoder_idle import audit
from lpu32_trace_utilization import measure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'compiler/tests'))
from deepseek_v41_qkv_norm_test import trace_times


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def replay_inputs(base, out):
    """Restore the accepted indexed-C2C binding if a later compile rewrote inputs.txt."""
    manifest=json.loads((base/'table_fixture_manifest.json').read_bytes())
    for name,entry in manifest.items():
        path=Path(name)
        if path.stat().st_size!=entry['bytes'] or digest(path)!=entry['sha256']:
            raise ValueError(f'Indexed C2C fixture drift at {path}')
    table,=(Path(k) for k in manifest if Path(k).name=='table_input.txt')
    inputs=base/'inputs.txt'
    lines=inputs.read_text().splitlines()
    signature=(base/'kernel.mlir').read_text(encoding='utf-8').split('func.func',1)[1].partition(')')[0]
    args=re.findall(r'%(\w+)\s*:\s*tensor<',signature)
    lookup=args.index('lookup')
    plan=json.loads((base/'graph_plan.json').read_bytes())
    binding,=(b for b in plan['input_sources'] if b['logical_argument']==lookup)
    assert binding['source_contiguous'] and binding['source_offset']==0 and binding['dtype']=='bf16'
    index=binding['binding_index']
    if lines[index].startswith('@table:') and Path(lines[index][7:]).resolve()==table.resolve():
        return inputs
    if any(s.startswith('@table:') for s in lines):
        raise ValueError('Unexpected indexed binding in baseline input manifest')
    lines[index]='@table:'+str(table)
    restored=out/'inputs.replay.txt'
    restored.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return restored


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('baseline',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('runtime',type=Path)
    cli.add_argument('--verify-completed',action='store_true')
    args=cli.parse_args()
    base,out,tools=(p.resolve() for p in (args.baseline,args.output,args.runtime))
    if base==out:
        raise ValueError('Replay output directory must be distinct from the accepted baseline')
    ref=json.loads((base/'summary.json').read_bytes())
    if ref['status']!='passed' or not ref['raw_macro']:
        raise ValueError('Expected accepted raw-macro baseline')
    out.mkdir(parents=True,exist_ok=True)
    inputs=replay_inputs(base,out)
    program=base/'program.ftlpu'
    manifest=json.loads((base/'compile_manifest.json').read_bytes())
    if digest(program)!=manifest['program']:
        raise ValueError('Compiled program differs from its acceptance manifest')
    cmd=[tools/'compiled_stage_file_runner.exe',program,inputs,out/'actual',out/'runtime.pipeline.csv']
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    old_log=(base/'execution.log').read_text()
    arch=re.search(r'sxm_architecture=(\w+)',old_log)[1]
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=arch,FTLPU_SESSION_PROGRESS='1')
    if not args.verify_completed:
        with (out/'execution.log').open('w') as stream:
            subprocess.run(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    log=(out/'execution.log').read_text()
    assert 'sxm_architecture='+arch in log
    runtime=dict(re.findall(r'(\w+)=(\d+)',log.splitlines()[-1]))
    assert int(runtime['outputs'])==len(ref['outputs']) and runtime['host_operations']=='0'
    for k in ('cycles','weight_page_prefetches','weight_page_prefetch_bytes','synchronized_writes',
              'table_input_rows','table_input_physical_bytes'):
        assert runtime[k]==ref['runtime'][k], (k,runtime[k],ref['runtime'][k])
    outputs={}
    for i,name in enumerate(ref['outputs']):
        h=digest(out/f'actual.{i}.bin')
        assert h==digest(base/f'actual.{i}.bin'),f'Output differs: {name}'
        outputs[name]=h
    target_entries=[(Path(k),v) for k,v in manifest['signatures'].items()
                    if Path(k).name in ('target_config.json','ftlpu-lpu32.json')]
    (target,target_hash),=target_entries
    if digest(target)!=target_hash:
        raise ValueError(f'Target configuration differs from the compiled baseline: {target}')
    export=[tools/'ftlpu_icu_program_export.exe',out/'actual.runtime.ftlpu',out/'runtime_icu_programs','--pre-execution-dir',out/'actual.pre_execution','--compute-imem-segments']
    with (out/'export.log').open('w') as stream:
        subprocess.run(export,stdout=stream,stderr=subprocess.STDOUT,check=True)
    info=json.loads((out/'runtime_icu_programs/program.json').read_bytes())
    assert info['transport_overlap_protocol'] and not info['overlap_analysis_fallback']
    timing=trace_times(out/'runtime.pipeline.csv')
    stats=dict(status='passed',scope=ref['scope'],precision=ref['precision'],raw_macro=True,
               outputs=ref['outputs'],metrics=ref['metrics'],runtime=runtime,timing=timing,
               execution_command=list(map(str,cmd)),export_command=list(map(str,export)),
               baseline=str(base),program_sha256=digest(program),inputs_manifest_sha256=digest(inputs),
               indexed_fixture_sha256=digest(base/'table_fixture_manifest.json'),
               target_sha256=digest(target),runner_sha256=digest(cmd[0]),identical_output_sha256=outputs)
    (out/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    utilization=measure(out)
    (out/'fu_utilization.json').write_text(json.dumps(utilization,indent=2)+'\n')
    audit(out,out/'idle')
    after,=json.loads((out/'idle/audit.json').read_bytes())['stages']
    baseline_id=out.name.removesuffix('_overlap')
    before,=json.loads((out.parent/baseline_id/'audit.json').read_bytes())['stages']
    baseline_fu=json.loads((base/'fu_utilization.json').read_bytes())
    if utilization['active']!=baseline_fu['active']:
        raise ValueError('Useful FU work changed in a transport-only replay')
    result=dict(status='passed',baseline_cycles=before['cold'],cycles=after['cold'],
                saved_cycles=before['cold']-after['cold'],baseline_idle=before['idle'],
                idle=after['idle'],idle_saved=before['idle']-after['idle'],
                baseline_page_wait=before['by_evidence']['page_wait'],page_wait=after['by_evidence']['page_wait'],
                baseline_ingress=ref['timing']['initial_ingress_cycles'],ingress=timing['initial_ingress_cycles'],
                baseline_lookup_cycles=int(ref['runtime']['table_input_cycles']),lookup_cycles=int(runtime['table_input_cycles']),
                baseline_readback=ref['timing']['diagnostic_readback_cycles'],
                diagnostic_readback_cycles=timing['diagnostic_readback_cycles'],identical_outputs=len(outputs),
                baseline_mxm=baseline_fu['mxm'],baseline_vxm=baseline_fu['vxm'],
                mxm=utilization['mxm'],vxm=utilization['vxm'])
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
