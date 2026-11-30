"""Check one routed expert from physical RCU Gather through tagged MEM Scatter."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from deepseek_v41_routed_expert_test import RESULTS, ROOT


def trace_span(path):
    with path.open(newline='') as f:
        return max(int(row['end'])+(int(row['inner_count'])-1)*int(row['inner_interval'])
                   +(int(row['outer_count'])-1)*int(row['outer_interval']) for row in csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-ffn',action='store_true',help='Verify the saved FFN execution instead of replaying it')
    parser.add_argument('--layer',type=int,choices=(0,1),default=0)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--weights',type=Path,help='Imported expert checkpoint directory')
    parser.add_argument('--build',type=Path,help='Compiler, runners and exporter for a new hardware run')
    args=parser.parse_args()
    prefix=f'deepseek_v41_flash_layer{args.layer}'
    build=args.build.resolve() if args.build else None
    out=(args.output or RESULTS/(prefix+'_multirow_expert_prefill')).resolve()
    out.mkdir(parents=True,exist_ok=True)
    weights=(args.weights or out/'weights').resolve()
    expert=json.loads((weights/'provenance.json').read_text())['expert']
    runtime=build/'runtime' if build else out/'row_io_toolchain'
    io=runtime/'expert_row_io_test.exe'
    baseline=build or RESULTS/'deepseek_v41_flash_layer0_routed_expert_prefill/toolchain'
    report=out/'multirow_summary.json'
    record=dict(status='running',layer=args.layer,expert=expert,
                scope='Isolated RCU gather, expert FFN, and MEM scatter with file-boundary tensors; unused slots retain the sentinel')
    report.write_text(json.dumps(record,indent=2))
    try:
        subprocess.run([io,RESULTS,out,str(expert)]+([str(args.layer)] if args.layer else []),check=True)
        if build:
            subprocess.run([runtime/'ftlpu_icu_program_export.exe',out/'gather/program.ftlpu',out/'gather/runtime_icu_programs'],check=True)
            with (out/'gather/runtime_icu_programs/rcu.icu.csv').open() as src:
                exported=[r['opcode'] for r in csv.DictReader(line for line in src if not line.startswith('#'))]
            with (out/'gather/runtime.pipeline.csv').open() as src:
                issued=[r['detail'].split()[0] for r in csv.DictReader(src) if r['resource']=='RCU.Command']
            assert exported==issued==['ROUTE_IMPORT_TOPK','ROUTE_PLAN','ROUTE_ADDR'],(exported,issued)
        ffn=[sys.executable,ROOT/'compiler/tests/deepseek_v41_routed_expert_test.py','--output',out,'--build',baseline,'--layer',str(args.layer)]
        subprocess.run(ffn+['--weights',weights]+(['--verify-execution'] if args.verify_ffn else []),check=True)
        subprocess.run([io,RESULTS,out,'scatter'],check=True)
        scatter=out/'scatter'
        subprocess.run([runtime/'ftlpu_icu_program_export.exe',scatter/'program.ftlpu',
                        scatter/'runtime_icu_programs','--compute-imem-segments'],check=True)
        ids=np.fromfile(RESULTS/(prefix+'_router_prefill')/'select/ids.u32','<u4').reshape(32,6)
        token,slot=np.nonzero(ids==expert)
        output=np.fromfile(out/'actual.3.bin','<u2').reshape(len(token),5120)
        restored=np.fromfile(scatter/'token_slot.bf16','<u2').reshape(32,6,5120)
        expected=np.full_like(restored,0x7fc1)
        expected[token,slot]=output
        np.testing.assert_array_equal(restored,expected)
        observed=(restored[token,slot].astype('<u4')<<16).view('<f4')
        reference=np.load(out/'reference.npz')['down'].astype('f8')
        errors=np.linalg.norm(observed-reference,axis=1)/np.linalg.norm(reference,axis=1)
        if not np.all(errors<=.003):
            raise ValueError(f'Per-token Down tolerance exceeded: {errors}')
        record.update(status='passed',tokens=token.tolist(),slots=slot.tolist(),
                      per_token_down_relative_l2=errors.tolist(),scatter_bf16_elements_checked=expected.size,
                      untouched_slots=32*6-len(token),
                      stage_trace_cycles={s:trace_span(out/s/'runtime.pipeline.csv') for s in ['gather','scatter']})
    except Exception as exc:
        record.update(status='failed',error=str(exc))
        raise
    finally:
        report.write_text(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
