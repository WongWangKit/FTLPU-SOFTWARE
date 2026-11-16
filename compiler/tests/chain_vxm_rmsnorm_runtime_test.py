"""Run nonzero RMSNorm through the shared, fixed-port chain VXM."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np


def bf16(value):
    bits = np.asarray(value, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('compile', 'runner', 'target-config', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--weight-bank',type=int,choices=(0,1))
    parser.add_argument('--sxm-architecture',choices=('wide','local'),default='local')
    parser.add_argument('--inspector',type=Path,
        help='Check the compiled resident gamma bank when exercising --weight-bank')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parents[1] / 'examples/rmsnorm/rmsnorm_32x1536.stablehlo.mlir'
    binary = out / 'rmsnorm.ftlpu'
    compile_command=[str(args.compile.resolve()), '--input', str(source),
                    '--target-config', str(args.target_config.resolve()),
                    '--output', str(binary), '--icu-compression','raw-macro',
                    '--sxm-architecture',args.sxm_architecture]
    if args.sxm_architecture=='wide':compile_command+=['--common-barrier']
    if args.weight_bank is not None:compile_command+=['--weight-bank',str(args.weight_bank)]
    subprocess.run(compile_command, check=True)
    gamma_bank=None
    if args.weight_bank is not None and args.sxm_architecture=='wide':
        if not args.inspector:raise ValueError('--inspector is required for the wide gamma bank regression')
        inspected=subprocess.check_output([str(args.inspector.resolve()),str(binary),'--physical-only'],text=True)
        (out/'bindings.txt').write_text(inspected)
        weight_lines=[line for line in inspected.splitlines() if line.startswith('binary binding ')
                      and ' access=0 role=weight ' in line]
        assert len(weight_lines)==1,weight_lines
        gamma_bank=int(re.search(r'\bbank=(\d+)',weight_lines[0])[1])
        banks=json.loads(args.target_config.read_text())['mem']['banks_per_slice']
        assert gamma_bank==(args.weight_bank+1)%banks,weight_lines[0]
    rng = np.random.default_rng(123)
    x = bf16(rng.normal(0, .3, (32, 1536)))
    weight = bf16(rng.uniform(.7, 1.3, 1536))
    inputs = []
    for name, value in [('x', x), ('weight', weight)]:
        path = out / (name + '.bin')
        (value.view(np.uint32) >> 16).astype('<u2').tofile(path)
        inputs.append(str(path))
    listing = out / 'inputs.txt'
    listing.write_text('\n'.join(inputs) + '\n', encoding='utf-8')
    env={k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=args.sxm_architecture)
    subprocess.run([str(args.runner.resolve()), str(binary), str(listing),
                    str(out / 'actual'), str(out / 'runtime.pipeline.csv')], check=True,env=env)
    actual = (np.fromfile(out / 'actual.0.bin', '<u2').astype(np.uint32) << 16).view(np.float32).reshape(x.shape)
    expected = bf16(x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6) * weight)
    error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    if not np.isfinite(actual).all() or error > .01:
        raise AssertionError(f'chain VXM RMSNorm NRMSE={error}')
    report = dict(status='passed', shape=list(x.shape), nrmse=error,
                  max_abs_error=float(np.max(np.abs(actual - expected))),
                  requested_weight_bank=args.weight_bank,resident_gamma_bank=gamma_bank,
                  sxm_architecture=args.sxm_architecture,compile_command=compile_command)
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
