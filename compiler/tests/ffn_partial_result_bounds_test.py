"""FFN Down must not write padded token rows outside its SRAM allocation."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from activation_batch_matmul_test import LogicalGraph, bf16, compile_graph, run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('build-dir','target-config','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--rows',type=int,nargs='+',default=[1,32])
    a=p.parse_args();root=a.output_dir.resolve();root.mkdir(parents=True,exist_ok=True)
    records=[]
    for rows in a.rows:
        out=root/f'rows{rows}';rng=np.random.default_rng(9371)
        x=bf16(rng.normal(0,.2,(rows,128)).astype('f4'))
        packed={name:rng.integers(-8,9,size=shape,dtype='i1') for name,shape in
                [('gate_proj',(256,128)),('up_proj',(256,128)),('down_proj',(128,256))]}
        scales={name:1/128 for name in packed}
        graph=LogicalGraph();result=graph.ffn(x,packed,scales)
        exe,env,binary=compile_graph(graph,[result],out,a.build_dir.resolve(),a.target_config.resolve())
        writes=[]
        for line in (out/'decoder_layer.schedule.mlir').read_text().splitlines():
            if 'ftlpu.schedule.mem_write ' not in line or 'binding_placement =' not in line:continue
            placement=line.split('placement = {',1)[1]
            base=int(re.search(r'base_row = (\d+)',placement).group(1))
            binding=placement.split('binding_placement = {',1)[1].split('}',1)[0]
            begin=int(re.search(r'base_row = (\d+)',binding).group(1))
            extent=int(re.search(r'instruction_count = (\d+)',binding).group(1))
            duration=int(re.search(r'duration = (\d+)',line).group(1))
            # Include the full affine domain, not only its first write.
            end=base+duration
            for prefix in ('repeat','wave'):
                count=re.search(r'\b'+prefix+r'_count = (\d+)',line)
                stride=re.search(r'\b'+prefix+r'_address_stride = (\d+)',line)
                if count and stride:end+=(int(count.group(1))-1)*int(stride.group(1))
            assert begin<=base and end<=begin+extent,(rows,base,end,begin,extent)
            writes.append((base,end))
        assert writes,'must check actual Down output writes'
        run([exe('runtime','compiled_stage_file_runner'),binary,out/'inputs.txt',out/'actual',out/'runtime.pipeline.csv'],out/'execution.log',env)
        gate=x@packed['gate_proj'].astype('f4').T/128
        up=x@packed['up_proj'].astype('f4').T/128
        expected=(gate/(1+np.exp(-gate))*up)@packed['down_proj'].astype('f4').T/128
        actual=(np.fromfile(out/'actual.0.bin','<u2').astype('u4')<<16).view('f4').reshape(x.shape)
        error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
        assert np.isfinite(actual).all() and error<.03,error
        records.append(dict(rows=rows,checked_writes=len(writes),nrmse=error))
    (root/'summary.json').write_text(json.dumps(dict(status='passed',cases=records),indent=2)+'\n')


if __name__=='__main__':main()
