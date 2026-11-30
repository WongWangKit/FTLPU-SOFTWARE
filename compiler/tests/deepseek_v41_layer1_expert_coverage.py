"""Import or replay the real L1 experts exercised by the accepted S32 Router fixture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from deepseek_v41_routed_expert_test import RESULTS, ROOT
from deepseek_v41_qkv_reference import REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('import','run'))
    parser.add_argument('--cached-index', type=Path)
    parser.add_argument('--endpoint', default='https://huggingface.co')
    parser.add_argument('--build', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--experts', type=int, nargs='+', help='Run only these Router-selected experts')
    parser.add_argument('--exclude', type=int, nargs='*', default=[], help='Experts already under test in another invocation')
    args = parser.parse_args()
    if args.jobs < 1 or (args.action == 'import' and not args.cached_index) or (args.action == 'run' and not args.build):
        parser.error('Provide positive jobs and --cached-index for import or --build for run')
    router = RESULTS/'deepseek_v41_flash_layer1_router_prefill'
    route_run = json.loads((router/'summary.json').read_text())
    assert route_run['revision'] == REVISION and route_run['status'] == 'passed'
    ids = np.fromfile(router/'select/ids.u32','<u4').reshape(route_run['sequence'],route_run['k'])
    base = RESULTS/'deepseek_v41_flash_layer1_moe_prefill'
    existing = RESULTS/'deepseek_v41_flash_layer1_routed_expert_prefill'
    existing_id = json.loads((existing/'weights/provenance.json').read_text())['expert']
    def action(expert):
        weights = existing/'weights' if expert == existing_id else base/'weights'/f'expert_{expert}'
        out = existing if expert == existing_id else base/'routed'/f'expert_{expert}'
        manifest = weights/'provenance.json'
        if args.action == 'import':
            if not manifest.exists():
                subprocess.run([sys.executable,ROOT/'compiler/tools/import_deepseek_v41_expert.py',
                                '--layer','1','--expert',str(expert),'--output',weights,
                                '--cached-index',args.cached_index,'--endpoint',args.endpoint],check=True)
            record = json.loads(manifest.read_text())
            assert record['revision'] == REVISION and record['layer'] == 1 and record['expert'] == expert
        else:
            report = out/'multirow_summary.json'
            if not report.exists() or json.loads(report.read_text())['status'] != 'passed':
                subprocess.run([sys.executable,ROOT/'compiler/tests/deepseek_v41_multirow_test.py','--layer','1',
                                '--build',args.build,'--output',out,'--weights',weights],check=True)
            if not (out/'fu_utilization.json').exists():
                subprocess.run([sys.executable,ROOT/'tools/lpu32_trace_utilization.py',out],check=True)
        return int(expert)
    # This harness builds checkpoint fixtures and individual branch controls. Executing
    # these files independently does not establish a device-dispatched MoE program.
    selected = np.unique(ids)
    if args.experts is not None:
        unknown = np.setdiff1d(args.experts, selected)
        if unknown.size:
            parser.error(f'Experts absent from Router output: {unknown.tolist()}')
        selected = np.unique(args.experts)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for expert in pool.map(action, np.setdiff1d(selected, args.exclude)):
            print(f'{args.action} expert {expert} verified',flush=True)


if __name__=='__main__':
    main()
