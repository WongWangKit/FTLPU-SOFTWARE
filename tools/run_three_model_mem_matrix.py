"""Run the declared three-model scopes on physical 20..44-slice targets.

Every cell keeps its own return code and receipt. Missing decode entries remain
pending/failed, never inferred from prefill or another hardware configuration.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/mem_parameterization'
SCOPES={
    'Q35-L':('prefill','Qwen3.5 official layer0 complete linear decoder, seq32, hidden/recurrent/Conv outputs'),
    'Q35-F-PLANAR':('prefill','Qwen3.5 official layer3 complete full-attention decoder, seq32, hidden/new KV'),
    'GLM-P-PLANAR':('prefill','GLM4 official complete layer0, seq32, hidden/new KV'),
    'DS-MHC':('prefill','DeepSeek official mHC subgraph, 32 tokens, six outputs; no complete MoE layer'),
    'DS-NORM':('prefill','DeepSeek official attention input/norm subgraph, seq32'),
    'DS-SWA':('prefill','DeepSeek official connected QKV/norm/RoPE/SWA subgraph, seq32'),
    'Q35-L-D':('decode','Qwen3.5 complete linear decoder, one token and nonzero recurrent/Conv history'),
    'Q35-F-D':('decode','Qwen3.5 complete full-attention decoder, past32/current1, hidden and preserved/appended KV'),
    'GLM-D':('decode','GLM4 complete decoder, past32/current1, hidden and preserved/appended KV'),
    'DS-MHC-D':('decode','DeepSeek stateless mHC for one current token; no complete MoE layer'),
    'DS-NORM-D':('decode','DeepSeek attention input/norm for one current token'),
    'DS-SWA-D':('decode','DeepSeek connected QKV/norm/RoPE/SWA, past32/current1, persistent KV'),
}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('build','prefill','decode','all','report'),default='all')
    p.add_argument('--slices',nargs='+',type=int,default=list(range(20,45,4)))
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--version',default='v81')
    p.add_argument('--report-dir',type=Path,help='Independent receipt directory for a concurrent matrix phase')
    p.add_argument('--prefill-matrix',type=Path,help='Wait for this matrix to validate the same-target prefill before stateful decode')
    p.add_argument('--resume',action='store_true',help='Retain completed cells only when target, executable hashes and actual artifacts still match')
    p.add_argument('--cases',nargs='+',choices=SCOPES)
    p.add_argument('--retain-glm-v80',action='store_true',help='Retain hash-verified actual v80 GLM runs when executable/target bytes match')
    a=p.parse_args()
    if not a.slices or any(n not in range(20,45,4) for n in a.slices) or a.jobs<1:p.error('supported physical configurations: 20,24,28,32,36,40,44')
    out=(a.report_dir or BASE/'three_model_20_44').resolve();out.mkdir(parents=True,exist_ok=True)
    path=out/'matrix.json';lock=threading.Lock()
    record=json.loads(path.read_text()) if path.exists() else dict(scope='declared layer/subgraph tests, not three full models',
        units='MEM slices per hemisphere',configurations={},builds={})
    for n in range(20,45,4):
        cells=record['configurations'].setdefault(str(n),{})
        for case,(phase,scope) in SCOPES.items():cells.setdefault(case,dict(status='pending',phase=phase,scope=scope))
    def save():
        record['updated_at']=datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(record,indent=2)+'\n')
        names=list(SCOPES)
        lines=['# 三模型 MEM 20–44 slices 验收矩阵','',
            '每半球 20/24/28/32/36/40/44 slices；保持每组 4 slices、8192 行/bank、两 bank。',
            'pending / running / failed 都不代表通过；数值通过必须有对应物理 CModel 回执。DeepSeek 范围为已声明子图，非完整 MoE decoder。','',
            '| 测试 | 阶段 | '+' | '.join(str(n) for n in range(20,45,4))+' |',
            '|---|---|'+'---|'*7]
        for case in names:
            lines.append('| '+case+' | '+SCOPES[case][0]+' | '+' | '.join(record['configurations'][str(n)][case]['status'] for n in range(20,45,4))+' |')
        lines+=['','## 测试边界','']+[f'- `{case}`: {scope}' for case,(_,scope) in SCOPES.items()]
        lines+=['','每项命令、实际工具链、返回码与原始回执路径见 [matrix.json](matrix.json)。']
        (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save()
    if a.phase=='report':return
    def call(cmd,log):
        with log.open('w',encoding='utf-8') as f:
            return subprocess.run(list(map(str,cmd)),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
    def build(n):
        target=BASE/f'generated_config/ftlpu-lpu32-mem{n}.json'
        directory=ROOT/f'build-ftlpu-mem{n}'
        commands=[['cmd','/c',ROOT/'tools/build_vs2026.cmd','-S',ROOT,'-B',directory,'-G','Ninja',
            '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_TRY_COMPILE_CONFIGURATION=Release','-DFTLPU_BUILD_COMPILER=OFF',
            '-DFTLPU_CMODEL_DIR='+str(ROOT.parent/'FTLPU-CMODEL'),'-DFTLPU_HARDWARE_CONFIG='+str(target),
            '-DPython3_EXECUTABLE='+sys.executable],
            ['cmd','/c',ROOT/'tools/build_vs2026.cmd','--build',directory,'--target',
             'compiled_stage_file_runner','ftlpu_icu_program_export','ftlpu_binary_inspect',
             'compiled_qwen_real_decoder_layer_runtime_test','--parallel','2'],
            [sys.executable,ROOT/'tools/freeze_mem_runtime_tools.py','--version',a.version,'--slices',n]]
        item=dict(status='running',version=a.version,phases=[])
        with lock:record['builds'][str(n)]=item;save()
        for i,cmd in enumerate(commands):
            log=out/f'build_mem{n}_{a.version}_{i}.log';code=call(cmd,log)
            with lock:
                item['phases'].append(dict(command=list(map(str,cmd)),returncode=code,log=str(log)))
                if code:item['status']='failed'
                save()
            if code:return False
        with lock:item['status']='passed';save()
        return True
    if a.phase in ('build','all'):
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            results=list(pool.map(build,a.slices))
        if not all(results):raise SystemExit(1)
        if a.phase=='build':return
    def retained(n,case,toolchain,target):
        if not a.retain_glm_v80 or case!='GLM-P-PLANAR' or n not in (20,24):return None
        acceptance=BASE/'glm_planar_acceptance/acceptance.json'
        old=json.loads(acceptance.read_text())['configurations'][str(n)]
        summary=old['summary']
        if summary['status']!='passed' or sha(target)!=old['target_sha256']:return None
        for name,digest in summary['executable_sha256'].items():
            area='compiler' if name=='ftlpu-compile' else 'runtime'
            if sha(toolchain/area/(name+'.exe'))!=digest:return None
        for artifact in old['artifacts'].values():
            if sha(ROOT/artifact['path'])!=artifact['sha256']:return None
        return dict(status='passed_existing',evidence=str(acceptance),actual_version='v80',reason='actual executed program, artifacts, target and compiler/runner hashes retained')
    def execute(task):
        n,case=task;target=BASE/f'generated_config/ftlpu-lpu32-mem{n}.json';toolchain=BASE/f'toolchain_mem{n}_{a.version}'
        try:
            completed=record['configurations'][str(n)][case].get('status')=='passed'
            dependency={'Q35-L-D':'Q35-L','Q35-F-D':'Q35-F-PLANAR',
                        'GLM-D':'GLM-P-PLANAR','DS-SWA-D':'DS-SWA'}.get(case)
            if a.prefill_matrix and dependency:
                import time
                if not completed:
                    with lock:
                        record['configurations'][str(n)][case].update(status='waiting_prefill',dependency=dependency);save()
                deadline=time.monotonic()+86400
                while True:
                    try:
                        upstream=json.loads(a.prefill_matrix.read_text()).get('configurations',{}).get(str(n),{}).get(dependency,{})
                    except (FileNotFoundError,json.JSONDecodeError):upstream={}
                    if upstream.get('status') in ('passed','passed_existing'):break
                    if upstream.get('status')=='failed':raise RuntimeError(f'prefill failed: mem{n} {dependency}')
                    if time.monotonic()>deadline:raise RuntimeError(f'prefill not completed within 24h: mem{n} {dependency}')
                    time.sleep(10)
            reuse=retained(n,case,toolchain,target)
            if reuse:
                with lock:record['configurations'][str(n)][case].update(reuse);save()
                return True
            if a.resume and completed:
                receipt=BASE/f'mem{n}/{case}.run.json'
                prior=json.loads(receipt.read_text()) if receipt.exists() else {}
                from run_mem_configuration_tests import CASES
                directory=BASE/f'mem{n}'/CASES[case]
                summary=json.loads((directory/'summary.json').read_text()) if (directory/'summary.json').exists() else {}
                valid=prior.get('status')=='passed' and prior.get('toolchain')==str(toolchain)
                valid &= prior.get('target_sha256')==sha(target) and summary.get('status')=='passed'
                valid &= bool(prior.get('executables')) and all((toolchain/name).exists() and sha(toolchain/name)==digest
                    for name,digest in prior.get('executables',{}).items())
                valid &= (directory/'runtime.pipeline.csv').exists() and (directory/'runtime_icu_programs/index.csv').exists()
                if valid:
                    with lock:
                        record['configurations'][str(n)][case].update(resumed_verified=True);save()
                    return True
            command=[sys.executable,ROOT/'tools/run_mem_configuration_tests.py','--slices',n,
                '--toolchain',toolchain,'--target-config',target,'--case',case]
            log=out/f'mem{n}_{case}_{a.version}.log'
            with lock:
                record['configurations'][str(n)][case].update(status='running',version=a.version,command=list(map(str,command)),log=str(log));save()
            code=call(command,log);receipt=BASE/f'mem{n}/{case}.run.json'
            result=json.loads(receipt.read_text()) if receipt.exists() else {}
            passed=code==0 and result.get('status')=='passed' and result.get('toolchain')==str(toolchain)
            with lock:
                record['configurations'][str(n)][case].update(status='passed' if passed else 'failed',returncode=code,receipt=str(receipt));save()
            return passed
        except Exception as e:
            with lock:record['configurations'][str(n)][case].update(status='failed',error=str(e));save()
            return False
    cases=a.cases or [case for case,(phase,_) in SCOPES.items() if a.phase=='all' or phase==a.phase]
    # Never overlap two configurations' work in the same fixed output directory.
    def configuration(n):return all([execute((n,case)) for case in cases])
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:results=list(pool.map(configuration,a.slices))
    if not all(results):raise SystemExit(1)


if __name__=='__main__':main()
