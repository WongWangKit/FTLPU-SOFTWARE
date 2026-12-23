#!/usr/bin/env python3
"""One dense Kernel function: gated GQA, residual, RMSNorm and native FFN."""
import argparse
import tempfile
import json
from qwen3_5_full_attention_decoder_layer_test import bind_dense_inputs, check_dense_stream, validate_head_norm_bindings
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qwen3_5_full_attention import (bf16,quantize,reference,
    dense_layer_source,dense_layer_inputs)


def check_invalid_route(opt, stream, common):
    # An out-of-bounds source must fail before scheduling or emitting inputs.
    broken, edits = re.subn(r'(element_runs = array<i64: [0-9]+, )[0-9]+',
                            r'\g<1>-1', stream, count=1)
    assert edits == 1
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / 'broken.stream.mlir'
        source.write_text(broken)
        result = subprocess.run(
            [str(opt.resolve()), '--input', str(source), '--output', str(source.with_suffix('.schedule')),
             '--pipeline', 'ftlpu-stream-to-schedule', *common], capture_output=True)
        assert result.returncode and b'invalid Stream element range' in result.stderr, result.stderr[-512:]
        assert not (source.parent / 'inputs.txt').exists()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('opt','compile','runner','target-config','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    c=dict(hidden_size=256,intermediate_size=384,num_attention_heads=2,
        num_key_value_heads=1,head_dim=256,rms_norm_eps=1e-6,
        rope_parameters=dict(rope_theta=1e7,partial_rotary_factor=.25))
    rng=np.random.default_rng(35084)
    weights={name:bf16(rng.normal(0,.04,shape).astype(np.float32)) for name,shape in (
        ('self_attn.q_proj',(1024,256)),('self_attn.k_proj',(256,256)),
        ('self_attn.v_proj',(256,256)),('self_attn.o_proj',(256,512)),
        ('mlp.gate_proj',(384,256)),('mlp.up_proj',(384,256)),('mlp.down_proj',(256,384)))}
    for name in ('self_attn.q_norm','self_attn.k_norm','input_layernorm','post_attention_layernorm'):
        weights[name]=bf16(rng.normal(0,.05,256).astype(np.float32))
    x=bf16(rng.normal(0,.5,(32,256)).astype(np.float32))
    packed,scales,effective=quantize(weights,c)
    common=['--target-config',str(a.target_config.resolve()),'--weight-bank','0',
        '--mxm-execution','ws','--ffn-schedule','fused','--projection-rope-overlap','off']
    # Destroy the source directory (including logical inputs) before starting
    # the replay process. The Stream file is the only artifact moved across.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        source=Path(tmp)/'layer.kernel.mlir'
        source.write_text(dense_layer_source(32,c,scales))
        bind_dense_inputs(source,source.parent,dense_layer_inputs(x,weights,packed))
        subprocess.run([str(a.opt.resolve()),'--input',str(source),'--output',str(source.parent/'layer.stream.mlir'),
            '--pipeline','ftlpu-kernel-to-stream',*common],check=True)
        stream=(source.parent/'layer.stream.mlir').read_text()
        check_dense_stream(stream)
        assert 'logical_input' not in stream and 'ftlpu.artifact_directory' not in stream
        (out/'layer.stream.mlir').write_text(stream)
        subprocess.run([str(a.compile.resolve()),'--input',str(source),
            '--input-stage','kernel','--output',str(source.parent/'direct.ftlpu'),*common],check=True)
        direct=(source.parent/'direct.ftlpu').read_bytes()
        packed_inputs=[Path(p).read_bytes() for p in (source.parent/'inputs.txt').read_text().splitlines()]
    subprocess.run([str(a.opt.resolve()),'--input',str(out/'layer.stream.mlir'),
        '--output',str(out/'layer.schedule.mlir'),'--pipeline','ftlpu-stream-to-schedule',*common],check=True)
    check_invalid_route(a.opt, stream, common)
    assert packed_inputs==[Path(p).read_bytes() for p in (out/'inputs.txt').read_text().splitlines()]
    validate_head_norm_bindings((out/'layer.schedule.mlir').read_text(),
        c['num_attention_heads']+c['num_key_value_heads'])
    subprocess.run([str(a.compile.resolve()),'--input',str(out/'layer.schedule.mlir'),
        '--input-stage','verified-schedule','--output',str(out/'layer.ftlpu'),
        '--target-config',str(a.target_config.resolve())],check=True)
    (out/'direct.ftlpu').write_bytes(direct)
    assert direct==(out/'layer.ftlpu').read_bytes(), \
        'direct compiler entry must use the same dense passes as the staged pipeline'
    subprocess.run([str(a.runner.resolve()),str(out/'layer.ftlpu'),str(out/'inputs.txt'),
        str(out/'actual'),str(out/'runtime.pipeline.csv')],check=True)
    actual=(np.fromfile(out/'actual.0.bin','<u2').astype(np.uint32)<<16).view(np.float32).reshape(x.shape)
    expected=reference(x,effective,c)
    error=np.linalg.norm(actual-expected)/np.linalg.norm(expected)
    cosine=np.dot(actual.ravel(),expected.ravel())/(np.linalg.norm(actual)*np.linalg.norm(expected))
    print(f'native dense decoder: nrmse={error:.7f}, cosine={cosine:.7f}',flush=True)
    assert np.isfinite(actual).all() and error<.03 and cosine>.999,(error,cosine)
    (out/'numerics.json').write_text(json.dumps(dict(config=c,tokens=32,seed=35084,
        shape=x.shape,precision='W8A16',nrmse=float(error),cosine=float(cosine),
        max_abs=float(np.max(np.abs(actual-expected))),bit_exact_program=True,
        packed_input_count=len(packed_inputs)),indent=2))


if __name__=='__main__':main()
