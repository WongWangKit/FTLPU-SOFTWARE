"""Exercise decode KV validator scope without claiming model execution.

The positive and prefix-corruption cases construct saved snapshots solely to
test the validator. The supplied actual snapshot is an observed failing run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('runtime-test','fixture-dir','actual-dir','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    fixture=out/'fixture';fixture.mkdir(exist_ok=True)
    observed=out/'observed_bad_current';observed.mkdir(exist_ok=True)
    for name in ('input.bf16.bin','golden.key.bf16.bin','golden.value.bf16.bin',
                 'past_key.bf16.bin','past_value.bf16.bin'):
        shutil.copy2(a.fixture_dir/name,fixture/name)
    for name in ('key','value'):
        shutil.copy2(a.actual_dir/f'{name}_cache.actual.bf16.bin',observed/f'{name}_cache.actual.bf16.bin')
    record=dict(scope='Saved decode KV validator regression only; constructed positive snapshots are not hardware results',
        runner_sha256=hashlib.sha256(a.runtime_test.read_bytes()).hexdigest(),cases=[])
    def run(name,directory,returncode,marker):
        command=[str(a.runtime_test.resolve()),'--validate-saved-kv',str(fixture),str(directory.resolve())]
        completed=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (out/(name+'.log')).write_text(completed.stdout)
        assert completed.returncode==returncode,(name,completed.returncode,completed.stdout)
        assert marker in completed.stdout,(name,completed.stdout)
        record['cases'].append(dict(name=name,returncode=returncode,command=command))
    run('actual_current_error',observed,1,'key_cache.current persistent KV state mismatch')
    valid=out/'constructed_valid';valid.mkdir(exist_ok=True)
    invalid=out/'constructed_prefix_error';invalid.mkdir(exist_ok=True)
    for name in ('key','value'):
        expected=(fixture/f'golden.{name}.bf16.bin').read_bytes()
        size=(observed/f'{name}_cache.actual.bf16.bin').stat().st_size
        snapshot=bytearray(expected+bytes(size-len(expected)))
        (valid/f'{name}_cache.actual.bf16.bin').write_bytes(snapshot)
        if name=='key':snapshot[0]^=1
        (invalid/f'{name}_cache.actual.bf16.bin').write_bytes(snapshot)
    run('constructed_valid',valid,0,'Saved Qwen decode KV validation passed (no model execution)')
    run('constructed_prefix_error',invalid,1,'modified the persistent KV prefix')
    record['status']='passed'
    (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))


if __name__=='__main__':main()
