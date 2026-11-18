import argparse
import hashlib
import json
from pathlib import Path
import shutil

p = argparse.ArgumentParser()
p.add_argument('--version', required=True)
p.add_argument('--slices', type=int, default=48)
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
base = root/'results/mem_parameterization'
build = base/(f'toolchain_mem{a.slices}_'+a.version)
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = dict(compiler_version='root frozen '+a.version,physical_runtime_slices=a.slices,files={})
for area,names,source in [
    ('compiler',['ftlpu-compile','ftlpu_opt','ftlpu-graph-compile'],base/('toolchain_'+a.version)),
    ('runtime',['compiled_stage_file_runner','ftlpu_icu_program_export','ftlpu_binary_inspect',
                'compiled_qwen_real_decoder_layer_runtime_test'],root/f'build-ftlpu-mem{a.slices}/runtime')]:
    (build/area).mkdir(parents=True,exist_ok=True)
    for name in names:
        src=source/(name+'.exe'); dst=build/area/src.name
        if dst.exists(): assert sha(dst)==sha(src),f'Frozen toolchain changed: {dst}'
        else:shutil.copy2(src,dst)
        manifest['files'][str(dst.relative_to(build))]=dict(source=str(src),sha256=sha(dst))
(build/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(build)
