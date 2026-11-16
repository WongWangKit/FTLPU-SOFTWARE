"""Replay an unchanged compiled model with a new paging implementation.

Only the runner/exporter may change. Inputs, target, compiled computation and
every output are checked against a previously independently validated run.
Python performs no layout, scheduling, paging, or model computation here.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from deepseek_v41_attention_input_test import check_icu_export
from deepseek_v41_qkv_norm_test import run, trace_times


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('directory','baseline','runner','exporter'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    folder,baseline=args.directory.resolve(),args.baseline.resolve()
    previous=json.loads((baseline/'summary.json').read_text())
    manifest=json.loads((baseline/'replay_manifest.json').read_text())
    assert previous['status']=='passed'
    old_tools={Path(manifest[key]).resolve() for key in ('runner','exporter')}
    for item in manifest['files']:
        path=Path(item['path']).resolve()
        if path not in old_tools:
            assert digest(path)==item['sha256'],f'unchanged replay input required: {path}'
    assert digest(folder/'program.ftlpu')==previous['signatures']['program']
    for item in manifest['outputs']:
        assert digest(baseline/Path(item['path']).name)==item['sha256'],'baseline output changed'
    record=copy.deepcopy(previous)
    for key in ('metrics','timing','runtime','icu_export_validation','validation_command'):
        record.pop(key,None)
    record.update(status='executing',command=[sys.executable,*sys.argv],
        replay_baseline=str(baseline),
        numerical_validation='Exact bytes of every output compared with the independently validated baseline; unchanged program and inputs required.')
    record['signatures'].update(runner=digest(args.runner),exporter=digest(args.exporter))
    (folder/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='wide',FTLPU_SESSION_PROGRESS='1')
    try:
        run([args.runner.resolve(),folder/'program.ftlpu',folder/'inputs.txt',folder/'actual',
            folder/'runtime.pipeline.csv'],folder/'execution.log',env)
        comparisons=[]
        for i,name in enumerate(record['outputs']):
            old,new=baseline/f'actual.{i}.bin',folder/f'actual.{i}.bin'
            assert old.read_bytes()==new.read_bytes(),f'output changed: {name}'
            comparisons.append(dict(name=name,bit_identical=True,sha256=digest(new)))
        run([args.exporter.resolve(),folder/'actual.runtime.ftlpu',folder/'runtime_icu_programs',
            '--pre-execution-dir',folder/'actual.pre_execution','--compute-imem-segments'],folder/'export.log',env)
        record['icu_export_validation']=check_icu_export(folder/'runtime_icu_programs')
        stats={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',(folder/'execution.log').read_text().splitlines()[-1])}
        assert stats['host_operations']==0 and stats['outputs']==len(record['outputs'])
        timing=trace_times(folder/'runtime.pipeline.csv')
        timing['weight_page_wait_cycles']=stats['weight_page_runtime_wait_cycles']
        timing['invocation_excluding_weight_page_wait_cycles']=timing['invocation_cycles']-timing['weight_page_wait_cycles']
        record.update(status='passed',metrics=previous['metrics'],runtime=stats,timing=timing,
            bit_identical_outputs=comparisons)
    except Exception as exc:
        record.update(status='failed',error=str(exc));raise
    finally:
        (folder/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(status=record['status'],timing=record['timing'],outputs_bit_identical=len(comparisons))))


if __name__=='__main__':main()
