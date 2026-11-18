"""Freeze the built compiler and the source provenance used for this acceptance."""
import argparse, hashlib, json, shutil, subprocess
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--version',required=True)
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
out=root/'results/mem_parameterization'/('toolchain_'+a.version)
out.mkdir(parents=True,exist_ok=True)
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
record={'files':{},'source':{}}
for name in ('ftlpu_opt.exe','ftlpu-compile.exe','ftlpu-graph-compile.exe'):
    src=root/'build-ftlpu-r-direct/compiler'/name
    dst=out/name
    if dst.exists():
        assert sha(dst)==sha(src),'Refusing to overwrite frozen tool: '+str(dst)
    else:
        shutil.copy2(src,dst)
    record['files'][name]={'sha256':sha(dst),'source':str(src)}
for repo in (root,root.parent/'FTLPU-CMODEL'):
    git=['git','-c','safe.directory='+repo.as_posix(),'-C',str(repo)]
    head=subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()
    patch=out/(repo.name+'.patch')
    patch.write_bytes(subprocess.check_output(git+['diff','HEAD','--binary','--no-ext-diff']))
    paths=subprocess.check_output(git+['diff','HEAD','--name-only'],text=True).splitlines()
    extras=subprocess.check_output(git+['ls-files','--others','--exclude-standard',
        'compiler','runtime','include','config','tools','tests','docs','README.md'],text=True).splitlines()
    sources={}
    for name in sorted(set(paths+extras)):
        src=repo/name
        if not src.is_file():continue
        sources[name]=sha(src)
        if name in extras:
            dst=out/'untracked_source'/repo.name/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
    record['source'][repo.name]={'head':head,'patch':patch.name,'patch_sha256':sha(patch),
        'working_tree_hashes':sources}
(out/'source_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
(out/'sha256.json').write_text(json.dumps([{'Path':str(out/name),'Hash':value['sha256']}
    for name,value in record['files'].items()],indent=2)+'\n')
print(out)
