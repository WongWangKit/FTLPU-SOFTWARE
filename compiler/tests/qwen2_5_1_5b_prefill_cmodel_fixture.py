#!/usr/bin/env python3
"""Prepare seq32 full-shape nonzero-Q/K Qwen data for the DDR-backed runner.

Uses the same deterministic W8A16 weights and hardware-aware NumPy reference
as the existing decode test. This is synthetic data, not an official checkpoint.
No physical placement, scheduling or host execution of runtime operators lives
in this fixture generator.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from qwen2_5_1_5b_decode_reference_test import make_fixture
from import_hf_decoder_layer import decoder_layer_reference, write_bf16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    activation, norm0, norm1, weights, scales, config, biases = make_fixture(32)
    activation = activation[:32]
    stages = {}
    expected = decoder_layer_reference(activation, norm0, norm1, weights,
        scales, config, biases, stage_outputs=stages)
    values = {'input': activation, 'golden': expected,
              'input_layernorm': norm0, 'post_attention_layernorm': norm1}
    values.update({role+'_bias': value for role, value in biases.items()})
    values.update({'golden.'+name: value for name, value in stages.items()})
    for name, value in values.items():
        write_bf16(out/(name+'.bf16.bin'), value)
    roles = ('query', 'key', 'value', 'output', 'gate', 'up', 'down')
    for role in roles:
        weights[role].astype('i1').tofile(out/(role+'.i8.bin'))
    np.asarray([scales[role] for role in roles], dtype='<f4').tofile(out/'quant_scales.f32.bin')
    coverage = {name: int(np.count_nonzero(stages[name])) for name in ('query','key')}
    if not all(coverage.values()):
        raise AssertionError('prefill must exercise nonzero Q and K')
    (out/'fixture.json').write_text(json.dumps(dict(
        weights='synthetic_full_shape_w8a16', sequence_length=32,
        config=config, input_shape=list(activation.shape), output_shape=list(expected.shape),
        state_shape=[32, 2, 128], nonzero=coverage,
        reference='Existing decode fixture weights and decoder_layer_reference',
        numeric_limits='Unchanged compiled_qwen_real_decoder_layer_runtime_test checks',
    ), indent=2)+'\n')
    print(f'Prepared Qwen2.5 seq32 full decoder fixture: {out}', flush=True)


if __name__ == '__main__':
    main()
