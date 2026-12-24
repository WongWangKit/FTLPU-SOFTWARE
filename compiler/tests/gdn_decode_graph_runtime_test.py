"""Packed graph producers must populate both hemispheres of decode recurrence."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from qwen3_5_logical_graph import LogicalGraph
from kernel_test_fixture import VectorGraph
from qwen3_5_decode_gdn_test import bf16, fixture, reference, reload_reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('compile', 'graph-compile', 'runner', 'target-config', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    for qkv in (False, True):
        for decay in (False, True):
            for beta in (False, True):
                produced = (qkv, qkv, qkv, decay, beta)
                for reload in (False, True):
                    run_case(a, produced, reload)


def run_case(a, producers, reload):
    mode = "upper16" if reload else "fp32"
    label = "_".join(key for key, enabled in zip(("qkv", "decay", "beta"), producers[2:]) if enabled)
    out = a.output_dir.resolve() / mode / (label or "direct")
    out.mkdir(parents=True, exist_ok=True)
    h, d = 2, 32
    values = list(fixture(3, h, d))
    # Nonzero, non-unit gates expose lost scalar broadcasts on either side.
    values[3][:] = [.7, .9]
    values[4][:] = [.3, .6]
    graph = LogicalGraph()
    produced = []
    for i, value in enumerate(values[:5]):
        dtype = 'bf16' if i < 3 else 'f32'
        shape = (1, h*d) if i < 3 else (1, h)
        if not producers[i]:
            produced.append(value.reshape(shape))
            continue
        g = VectorGraph(graph, f'producer{i}', [(value.reshape(shape), dtype)])
        produced.append(g.finish(g.add(0, kind='multiply', immediate=1, dtype=dtype)))
    result = graph.delta(*produced, values[5].reshape(h*d, d),
        SimpleNamespace(num_value_heads=h, key_head_dim=d, value_head_dim=d))
    logical = graph.write(out / 'logical', result)
    kernel, binary = out / 'graph.mlir', out / 'graph.ftlpu'
    commands = [
        [a.graph_compile, '--input', logical, '--output', kernel, '--emit-kernel'],
        [a.compile, '--input', kernel, '--input-stage', 'kernel', '--output', binary,
         '--mxm-execution', 'ws'],
    ]
    for i, command in enumerate(commands):
        with (out / f'compile{i}.log').open('w') as log:
            subprocess.run(list(map(str, command + ['--target-config', a.target_config.resolve()])),
                stdout=log, stderr=subprocess.STDOUT, check=True)
        if i == 0 and reload:
            kernel.write_text(kernel.read_text().replace('module {',
                'module attributes {ftlpu.vector_bf16_spill = true} {', 1))
    with (out / 'execution.log').open('w') as log:
        subprocess.run(list(map(str, [a.runner, binary, out/'inputs.txt', out/'actual'])),
            stdout=log, stderr=subprocess.STDOUT, check=True)
    actual = [(np.fromfile(out/'actual.0.bin', '<u2').astype('u4') << 16).view('f4').reshape(h,d),
        np.fromfile(out/'actual.1.bin', '<f4').reshape(h,d,d)]
    if reload:
        expected = reload_reference(*values)
    else:
        y, state = reference(*values)
        expected = (bf16(y.astype("f4")), state)
    if not all(np.isfinite(x).all() for x in actual):
        raise ValueError(f"nonfinite scan result in {out}")
    errors = [float(np.linalg.norm(x-y)/np.linalg.norm(y)) for x,y in zip(actual,expected)]
    if not (errors[0] < .0002 and errors[1] < .00001):
        raise ValueError(f"{out}: {errors}")
    (out/'summary.json').write_text(json.dumps(dict(status='passed', mode=mode, errors=errors), indent=2))
    print(mode, label or 'direct', errors)


if __name__ == '__main__':
    main()
