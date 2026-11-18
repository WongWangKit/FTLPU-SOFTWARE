"""Recompile saved Kernel IR in an isolated artifact directory and compare bytes.

Only identical program AND packed input bytes can retain earlier numerical
evidence. A different program must be executed again; this is not a numerical
test. The source result directory is never used as a compiler output directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from run_mem_configuration_tests import ROOT, CASES


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--slices',type=int,nargs='+',required=True)
    p.add_argument('--cases',nargs='+',choices=CASES,required=True)
    p.add_argument('--version',default='v92')
    a=p.parse_args();base=ROOT/'results/mem_parameterization'
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    for n in a.slices:
        for case in a.cases:
            src=base/f'mem{n}'/CASES[case]
            out=base/'three_model_20_44/equivalence'/a.version/f'mem{n}'/case
            out.mkdir(parents=True,exist_ok=True)
            kernel=src/('decoder_layer.kernel.mlir' if case=='Q35-L' else 'kernel.mlir')
            program=src/('decoder_layer.ftlpu' if case=='Q35-L' else 'program.ftlpu')
            summary=json.loads((src/'summary.json').read_text())
            if summary.get('status')!='passed':
                print(n,case,'skip incomplete',flush=True);continue
            source=kernel.read_text(encoding='utf-8')
            source,count=re.subn(r'ftlpu.artifact_directory\s*=\s*"(?:[^"\\]|\\.)*"',
                lambda m:'ftlpu.artifact_directory = '+json.dumps(str(out)),source)
            assert count==1,(kernel,count)
            (out/'kernel.mlir').write_text(source,encoding='utf-8')
            tool=base/f'toolchain_mem{n}_{a.version}/compiler/ftlpu-compile.exe'
            target=base/f'generated_config/ftlpu-lpu32-mem{n}.json'
            cmd=[str(tool),'--input',str(out/'kernel.mlir'),'--input-stage','kernel',
                 '--output',str(out/'program.ftlpu'),'--target-config',str(target),
                 '--icu-compression','raw-macro']
            if case not in ('DS-MHC','DS-MHC-D'):cmd+=['--mxm-execution','ws']
            if case in ('Q35-L','Q35-F-PLANAR','GLM-P-PLANAR'):cmd+=['--ffn-schedule','fused']
            if case=='Q35-L':cmd+=['--sxm-architecture','wide']
            with (out/'compile.log').open('w') as f:
                code=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
            record=dict(case=case,slices=n,version=a.version,command=cmd,returncode=code,
                        source_kernel_sha256=sha(kernel),source_program_sha256=sha(program),
                        source_summary_sha256=sha(src/'summary.json'),compiler_sha256=sha(tool),target_sha256=sha(target))
            if code==0:
                record['compiled_program_sha256']=sha(out/'program.ftlpu')
                record['program_identical']=record['source_program_sha256']==record['compiled_program_sha256']
                old=[Path(s.strip()) for s in (src/'inputs.txt').read_text().splitlines() if s.strip()]
                new=[Path(s.strip()) for s in (out/'inputs.txt').read_text().splitlines() if s.strip()]
                record['inputs_identical']=len(old)==len(new) and all(sha(x)==sha(y) for x,y in zip(old,new))
                record['input_sha256']=[sha(x) for x in new]
                record['equivalent']=record['program_identical'] and record['inputs_identical']
            else:record['equivalent']=False
            (out/'equivalence.json').write_text(json.dumps(record,indent=2)+'\n')
            print(n,case,'equivalent' if record['equivalent'] else 'RERUN REQUIRED',flush=True)


if __name__=='__main__':main()
