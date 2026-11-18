"""Validate all declared scopes with one frozen compiler/runtime generation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from collect_three_model_mem_acceptance import digest, read
from run_mem_configuration_tests import ROOT, CASES
from run_three_model_mem_matrix import SCOPES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version',default='v92')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--slices',type=int,nargs='+',default=list(range(20,45,4)))
    p.add_argument('--cases',nargs='+',choices=SCOPES)
    p.add_argument('--report-dir',type=Path,help='Separate receipt writer for disjoint configuration batches')
    a=p.parse_args();base=ROOT/'results/mem_parameterization'
    out=(a.report_dir or base/'three_model_20_44/final').resolve();out.mkdir(parents=True,exist_ok=True)
    matrix=out/'matrix.json';record=read(matrix)
    record.setdefault('configurations',{})
    lock=threading.Lock()
    def save(n,case,**values):
        with lock:
            cell=record['configurations'].setdefault(str(n),{}).setdefault(case,{})
            cell.update(values)
            record['updated_at']=datetime.now(timezone.utc).isoformat()
            matrix.write_text(json.dumps(record,indent=2)+'\n')
    def state_current(summary):
        if summary.get('state_source'):
            if any(not (Path(summary['state_source'])/k).is_file() or digest(Path(summary['state_source'])/k)!=v for k,v in summary.get('state_sha256',{}).items()):return False
        state=summary.get('persistent_state',{})
        if isinstance(state,dict) and state.get('source'):
            if not (Path(state['source'])/'actual.7.bin').is_file() or digest(Path(state['source'])/'actual.7.bin')!=state.get('sha256'):return False
        return True
    def call(cmd,log):
        with log.open('w') as f:return subprocess.run(list(map(str,cmd)),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
    def run_config(n):
        for case in (a.cases or SCOPES):
            # Graceful checkpoint for switching compiler generations: finish
            # in-flight children before stopping, including on Windows jobs.
            if (out/'STOP').exists():return
            directory=base/f'mem{n}'/CASES[case]
            receipt=base/f'mem{n}/{case}.run.json'
            target=base/f'generated_config/ftlpu-lpu32-mem{n}.json'
            toolchain=base/f'toolchain_mem{n}_{a.version}'
            save(n,case,status='waiting_existing',version=a.version,phase=SCOPES[case][0],scope=SCOPES[case][1])
            deadline=time.monotonic()+86400
            while read(receipt).get('status')=='running':
                if time.monotonic()>deadline:raise RuntimeError(f'existing run timeout: {n} {case}')
                time.sleep(10)
            summary=read(directory/'summary.json');prior=read(receipt)
            valid=summary.get('status')=='passed' and state_current(summary)
            expected_target=summary.get('target_sha256',summary.get('signatures',{}).get('target'))
            valid &= (expected_target or prior.get('target_sha256'))==digest(target)
            valid &= (directory/'runtime.pipeline.csv').is_file() and (directory/'runtime_icu_programs/index.csv').is_file()
            source=directory/('decoder_layer.ftlpu' if case=='Q35-L' else 'program.ftlpu')
            if valid:
                expected=summary.get('program_sha256',summary.get('compiler_binary_sha256',summary.get('signatures',{}).get('program')))
                valid &= not expected or digest(source)==expected
            proof=None
            if valid and prior.get('toolchain')==str(toolchain) and prior.get('status')=='passed':
                valid &= prior.get('target_sha256')==digest(target)
                valid &= bool(prior.get('executables')) and all(digest(toolchain/name)==sha for name,sha in prior['executables'].items())
                if valid:proof='actual_execution_with_final_tools'
            elif valid:
                save(n,case,status='checking_equivalence')
                eqdir=base/'three_model_20_44/equivalence'/a.version/f'mem{n}'/case
                eq=read(eqdir/'equivalence.json')
                current=eq.get('source_program_sha256')==digest(source) and eq.get('source_summary_sha256')==digest(directory/'summary.json')
                current &= eq.get('compiler_sha256')==digest(toolchain/'compiler/ftlpu-compile.exe')
                if not current:
                    cmd=[sys.executable,ROOT/'tools/check_mem_compiler_equivalence.py','--slices',n,'--cases',case,'--version',a.version]
                    code=call(cmd,out/f'mem{n}_{case}_equivalence.log')
                    eq=read(eqdir/'equivalence.json') if code==0 else {}
                # The actual execution must also have used the same physical runner.
                old_runner=summary.get('executable_sha256',{}).get('compiled_stage_file_runner')
                old_runner=old_runner or prior.get('executables',{}).get('runtime\\compiled_stage_file_runner.exe')
                valid=eq.get('equivalent',False) and old_runner==digest(toolchain/'runtime/compiled_stage_file_runner.exe')
                if valid:proof=str(eqdir/'equivalence.json')
            if proof:
                save(n,case,status='passed',compiler_validation=proof,actual_toolchain=prior.get('toolchain'),
                     receipt=str(receipt),summary=str(directory/'summary.json'))
                print(n,case,'retained with final-tool proof',flush=True);continue
            cmd=[sys.executable,ROOT/'tools/run_mem_configuration_tests.py','--slices',n,'--case',case,
                 '--toolchain',toolchain,'--target-config',target]
            log=out/f'mem{n}_{case}_{a.version}.log'
            save(n,case,status='running',command=list(map(str,cmd)),log=str(log))
            code=call(cmd,log);passed=code==0 and read(receipt).get('status')=='passed'
            save(n,case,status='passed' if passed else 'failed',returncode=code,receipt=str(receipt),
                 compiler_validation='actual_execution_with_final_tools' if passed else None)
            print(n,case,'passed' if passed else 'FAILED',flush=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:list(pool.map(run_config,a.slices))
    cells=[c for row in record['configurations'].values() for c in row.values()]
    if (out/'STOP').exists():
        print('Stopped at a completed-cell boundary; resume by removing STOP.',flush=True)
        return
    if any(c.get('status')!='passed' for c in cells):raise SystemExit(1)


if __name__=='__main__':main()
