"""Exact small-integer/dyadic probes of grouped NVX1 operations on LPU32."""
from nvx1_operator_coverage_test import cases, source
from nvx1_model_regression_test import bf16_bits, execute_resident_kernel, check_native_exports
import argparse
import json
from pathlib import Path
import numpy as np


def reference(name, args):
    a = args[0]
    if name == "scan":
        return a.cumsum(axis=0)
    if name == "causal":
        # A descending ramp makes every invalid exp overflow when the
        # mask is applied too late. Keep valid deltas at zero or negative.
        a[:] = -np.arange(32)[:, None]*128
        return np.broadcast_to(np.eye(32, dtype='f4').reshape(-1, 1), (1024, 2))
    b = args[-1]
    if name.startswith("add"):
        return a+b
    if name == "l2":
        # Unit basis vectors have one nonzero per row. The epsilon
        # correction is below half a BF16 ULP at 1.
        a.fill(0)
        a[np.arange(len(a)), np.arange(len(a))] = 1
        return a
    if name == "gate":
        b.fill(0)
        return a*.5
    if name == "softmax":
        a.fill(0)
        return np.full_like(a, 1/a.shape[1])
    if name == "log":
        a.fill(1)
        return np.zeros_like(a)
    groups = lambda x: x.reshape(2, 32, 32)
    heads = lambda x: x.reshape(32, 2, 32).transpose(1, 0, 2)
    if name == "weighted_gram":
        return (heads(a) @ heads(a).transpose(0, 2, 1))*groups(b.T)
    if name == "cross_gram":
        return heads(a) @ heads(b).transpose(0, 2, 1)
    if name == "head_scale":
        return heads(a)*b.T[:, :, None]
    if name == "gram_row_scale":
        return groups(a)*b.T[:, :, None]
    if name == "head_mask":
        return groups(a)*b
    if name == "head_last_row_scale_transpose":
        return (heads(a)*b[-2:, :, None]).transpose(0, 2, 1)
    if name in ("head_matmul", "head_cross_product"):
        return groups(a) @ groups(b)
    if name.startswith("unit_lower"):
        if name == 'unit_lower_inverse':
            groups(b)[:] = np.eye(32)
        # Accumulate corrections in program order with no double precision solve.
        y = groups(b).copy()
        for i in range(31):
            y[:, i+1:] -= groups(a)[:, i+1:, i:i+1]*y[:, i:i+1]
        return y
    raise ValueError(name)


def run(opts):
    errors = []
    for index, (name, op, shapes, result, attrs) in enumerate(cases(32)):
        rng = np.random.default_rng(170 + index)
        if opts.case and name not in opts.case:
            continue
        out = (opts.out/name).resolve()
        out.mkdir(exist_ok=True, parents=True)
        (out/'kernel.mlir').write_text(source(op, shapes, result, attrs, out))
        inputs = [rng.integers(-8, 9, (r, c)).astype('f4')/16 for r, c, _ in shapes]
        ref = reference(name, inputs)
        for i, (a, (_, _, dtype)) in enumerate(zip(inputs, shapes)):
            (bf16_bits(a) if dtype == 'bf16' else a).tofile(out/f'arg{i}.bin')
        expected = bf16_bits(ref) if result.endswith("bf16") else ref
        row = dict(operation=name, elements=expected.size, status='failed')
        try:
            execute_resident_kernel(opts, out, row)
            assert check_native_exports(out/'actual.runtime.ftlpu', out/'runtime_icu_programs', {'NVX1'})
            got = np.fromfile(out/'actual.0.bin', expected.dtype).reshape(ref.shape)
            row['changed'] = int(np.count_nonzero(got != expected))
            expected.tofile(out/'expected.bin')
            assert not row['changed'], (row['changed'], got.flat[0], expected.flat[0])
            row['status'] = 'passed'
            print(name, 'passed', flush=True)
        except Exception as exc:
            errors.append(name)
            row['error'] = str(exc)
            print(name, str(exc)[-160:], flush=True)
        (out/'summary.json').write_text(json.dumps(row, indent=2))
    assert not errors, errors


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('build-dir', 'target-config', 'out'):
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--case', action='append')
    run(p.parse_args())
