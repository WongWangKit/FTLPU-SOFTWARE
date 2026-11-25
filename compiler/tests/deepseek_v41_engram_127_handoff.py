"""Exercise Engram hash history at 127+1+1+1 and the compiled planar C2C inputs."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
from deepseek_v41_swa_test import Model
from prepare_deepseek_v41_engram_lookup import hash_reference


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ['compiler','runtime-dir','lookup-dir','target-config','output-dir']:
        parser.add_argument('--'+opt,type=Path,required=True)
    args=parser.parse_args()
    out=args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    lookup=args.lookup_dir.resolve()
    runtime=args.runtime_dir.resolve()
    # Repeat the sentence span with a four-token overlap already in the real
    # fixture. Every n-gram at a wrap therefore has an imported embedding.
    ids=np.loadtxt(lookup/'token_ids.txt',dtype=np.int64)
    period=next(i for i in range(2,len(ids)-4) if np.array_equal(ids[i:i+4],ids[1:5]))
    tokens=np.r_[ids[0],np.resize(ids[1:period],129)]
    np.savetxt(out/'tokens.txt',tokens,fmt='%d')
    cfg=np.fromstring((lookup/'hash_config.txt').read_text(),dtype=np.int64,sep=' ')
    vocab,_,pad,heads,n=cfg[:5];p=5+n;end=p+(n-1)*heads
    token_map=cfg[end:]
    assert len(token_map)==vocab
    gold=hash_reference(tokens,token_map,token_map[pad],cfg[5:p],cfg[p:end].reshape(n-1,heads))
    subprocess.run([runtime/'ftlpu_engram_hash.exe',lookup/'hash_config.txt',out/'tokens.txt',out/'ids.bin','--prefill','127'],check=True)
    actual=np.fromfile(out/'ids.bin','<u8').reshape(gold.shape)
    np.testing.assert_array_equal(actual,gold)
    original=np.fromfile(lookup/'hash.expected.u64.bin','<u8')
    emb=np.fromfile(lookup/'lookup.expected.bf16.bin','<u2').reshape(len(original),256)
    rows={int(idx):vec for idx,vec in zip(original,emb)}
    magic,geometry,_,rowfile,payload=(lookup/'table_input.txt').read_text().splitlines()
    base,count,_,stride=map(int,geometry.split())
    assert magic=='BF16_ROW_TABLE_V1' and stride==512
    summary=dict(scope='L1 Engram host hash and device indexed lookup ingress only',hash='passed',
                 hash_columns=int(gold.shape[1]),tokens=130,prefill_tokens=127,steps=[])
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    done=set()
    for start,length in [(0,32),(32,32),(64,32),(96,31),(127,1),(128,1),(129,1)]:
        stage=out/f'pos{start}';stage.mkdir(exist_ok=True)
        program=out/f'layout{length}';program.mkdir(exist_ok=True)
        if length not in done:
            model=Model(program,False)
            x=model.input('embedding',np.zeros((length,6144),dtype='f4'))
            y=model.op('consume','vector_alu',[x,x],(length,6144),'kind="add",reduce=false,use_immediate=true,immediate=0.0:f32')
            model.write([y])
            with (program/'compile.log').open('w') as log:
                subprocess.run([args.compiler.resolve(),'--input',program/'kernel.mlir','--input-stage','kernel','--target-config',args.target_config.resolve(),'--icu-compression','raw-macro','--output',program/'program.ftlpu'],stdout=log,stderr=subprocess.STDOUT,check=True)
            done.add(length)
        seen=0
        plan=json.loads((program/'graph_plan.json').read_text())
        bindings=sorted((b for b in plan['input_sources'] if b['logical_argument']==0),key=lambda b:b['source_offset'])
        for b in bindings:
            nrows,width=b['shape']
            assert b['source_contiguous'] and width==6144 and b['source_offset']==seen*width
            part=stage/('binding'+str(b['binding_index']))
            part.mkdir(exist_ok=True)
            indices=actual[start+seen:start+seen+nrows].ravel()
            indices.tofile(part/'ids.bin')
            np.stack([rows[int(k)] for k in indices]).tofile(part/'expected.bin')
            (part/'table.txt').write_text('\n'.join(['BF16_ROW_TABLE_INDEXED_V1',geometry+' '+str(base+count*stride),str(part/'ids.bin'),str(lookup/rowfile),str(lookup/payload)])+'\n')
            subprocess.run([runtime/'row_table_compiled_binding_test.exe',program/'program.ftlpu',str(b['binding_index']),part/'table.txt',part/'expected.bin',part],check=True)
            table=part/'table'
            subprocess.run([runtime/'ftlpu_icu_program_export.exe',table/'runtime.ftlpu',table/'runtime_icu_programs','--pre-execution-dir',table/'pre_execution'],check=True)
            seen+=nrows
        assert seen==length
        summary['steps'].append(dict(position=start,tokens=length,exact_bytes=length*6144*2))
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
    summary.update(status='passed')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
