#!/usr/bin/env python3
"""Run a real Qwen3.5 full-attention decoder layer through one ICU program."""
import csv
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qwen3_5_full_attention import load, quantize, dense_layer_source, dense_layer_inputs, reference, bf16


def bind_dense_inputs(source, out, values):
    # Keep logical inputs separate from packed bindings written by the compiler.
    files = []
    for i, (value, dtype) in enumerate(values):
        path = out / f"logical_input{i}.bin"
        data = (bf16(value).view(np.uint32) >> 16).astype('<u2') if dtype == 'bf16' else value.astype('i1')
        data.tofile(path)
        files.append(path.resolve().as_posix())
    header, body = source.read_text().split("\n", 1)
    assert header.endswith(" {")
    header = header[:-2] + " attributes {ftlpu.logical_inputs=" + json.dumps(files) + \
        ",ftlpu.artifact_directory=" + json.dumps(out.resolve().as_posix()) + "} {"
    source.write_text(header + "\n" + body)


def check_dense_stream(stream):
    assert 'ftlpu.stream_graph' in stream and 'ftlpu.stream.region' in stream
    assert 'ftlpu.schedule.' not in stream and 'ftlpu.command.' not in stream
    assert 'ftlpu.connected_graph_schedule' not in stream
    assert 'ftlpu.tensor.replay_kind' not in stream
    assert not re.search(r'ftlpu\.(kernel|plan|tensor)\.\w+\s',stream)
    assert 'ftlpu.stream.vxm' in stream and 'ftlpu.stream.mxm' in stream
    assert '.sigmoid' in stream and '.normalize' in stream
    assert '.output_gate' in stream and '.core' in stream
    assert 'ftlpu.stream.write' in stream


def metrics(actual, expected):
    a,b=actual.astype(np.float64).ravel(),expected.astype(np.float64).ravel()
    if not np.isfinite(a).all(): raise AssertionError('non-finite CModel output')
    return dict(max_abs=float(np.max(np.abs(a-b))),nrmse=float(np.linalg.norm(a-b)/np.linalg.norm(b)),
                cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))))


def validate_head_norm_bindings(schedule, expected_heads):
    """Internal projected heads must never inherit paged-weight relocation."""
    lines=schedule.splitlines()
    # A tiled graph has one internal input per head and tile. The gamma
    # and causal mask live in physical input slots throughout prefetch.
    bindings=[line for line in lines if 'ftlpu.schedule.binding ' in line]
    projected=[line for line in bindings if re.search(
        r'name = "[^"]+\.(?:query|key)_norm\.head\d+\.rows\d+\.c\d+\.squares\.operand"',line)]
    if projected:
        names={re.search(r'(query|key)_norm\.head\d+',line)[0] for line in projected}
        assert len(names)==expected_heads,names
        assert all('access = "internal"' in line and 'paged_weight' not in line for line in projected)
        active=[line for line in bindings if 'access = "input"' in line]
        gamma=[line for line in active if re.search(r'(?:query|key)_norm\.head\d+.*\.scaled\.input1"',line)]
        masks=[line for line in active if '.mask.input1"' in line]
        assert gamma and masks,'expected bound head weights and causal mask'
        weights=set()
        for line in active:
            for v in re.findall(r'page_storage_slices = \[([^]]+)\]',line):
                weights.update(map(int,v.split(',')))
        for line in gamma+masks:
            slices=re.search(r'\bslices = \[([^]]+)\]',line)[1]
            assert 'paged_weight' not in line and weights.isdisjoint(map(int,slices.split(','))),line
        return
    heads=[i for i,line in enumerate(lines) if 'ftlpu.schedule.binding ' in line
        and re.search(r'name = "attention\.(?:query|key)_norm_input\.head\d+"',line)]
    if len(heads)!=expected_heads:
        raise AssertionError('missing internal Q/K head-normalization bindings')
    def integer(line,key):
        match=re.search(r'\b'+key+r' = (-?\d+) : i64',line)
        if not match:raise AssertionError(f'missing head-normalization {key}')
        return int(match.group(1))
    for index,begin in enumerate(heads):
        binding=lines[begin]
        if 'access = "internal"' not in binding:
            raise AssertionError('projected head is incorrectly declared as an external input')
        placement=re.search(r'placement = (\{[^{}]+\})',binding).group(1)
        slices=[int(v) for v in re.search(r'slices = \[([^\]]+)\]',placement).group(1).split(',')]
        bank,base,rows=(integer(placement,k) for k in ('bank','base_row','instruction_count'))
        end=heads[index+1] if index+1<len(heads) else len(lines)
        seen=set()
        for line in lines[begin+1:end]:
            if 'ftlpu.schedule.mem_transfer ' not in line or 'opcode = "read"' not in line:
                continue
            stream=integer(line,'packed_stream')
            if stream not in (16,17) or integer(line,'slice')!=slices[stream-16]:continue
            if integer(line,'repeat_count')!=rows:continue
            if ('address_binding' in line or integer(line,'bank')!=bank
                    or integer(line,'address')!=base):
                raise AssertionError('internal head-normalization read was relocated to external storage')
            seen.add((integer(line,'hemisphere'),stream))
            if len(seen)==4:break
        if seen!={(side,stream) for side in (0,1) for stream in (16,17)}:
            raise AssertionError('head normalization does not read both complete internal planar replicas')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('compile','runner','model-dir','output-dir','target-config'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--opt',type=Path)
    p.add_argument('--graph-compile',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--layer',type=int,default=3)
    p.add_argument('--seq-len',type=int,default=32)
    p.add_argument('--sxm-architecture',choices=('fifo','wide'),default='fifo')
    p.add_argument('--compile-only',action='store_true')
    p.add_argument('--validate-only',action='store_true')
    a=p.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    x,weights,config,provenance=load(a.model_dir,a.layer,a.seq_len)
    packed,scales,quantized=quantize(weights,config)
    binary=out/'decoder_layer.ftlpu';prefix=out/'resident'
    if not a.validate_only:
        (out/'summary.json').unlink(missing_ok=True)
        (out/'graph_plan.json').unlink(missing_ok=True)
        source=out/'decoder_layer.kernel.mlir'
        source.write_text(dense_layer_source(len(x),config,scales))
        bind_dense_inputs(source, out, dense_layer_inputs(x, weights, packed))
        opt=a.opt or a.compile.resolve().with_name('ftlpu_opt.exe' if sys.platform=='win32' else 'ftlpu_opt')
        common=['--target-config',str(a.target_config.resolve()),'--weight-bank','0',
            '--mxm-execution','ws','--ffn-schedule','fused','--projection-rope-overlap','off',
            '--sxm-architecture',a.sxm_architecture]
        subprocess.run([str(opt),'--input',str(source),'--output',str(out/'decoder_layer.stream.mlir'),
            '--pipeline','ftlpu-kernel-to-stream',*common],check=True)
        stream=(out/'decoder_layer.stream.mlir').read_text()
        check_dense_stream(stream)
        subprocess.run([str(opt),'--input',str(out/'decoder_layer.stream.mlir'),'--output',str(out/'decoder_layer.schedule.mlir'),
            '--pipeline','ftlpu-stream-to-schedule',*common],check=True)
        if a.sxm_architecture in ('fifo','wide'):
            validate_head_norm_bindings((out/'decoder_layer.schedule.mlir').read_text(),
                config['num_attention_heads']+config['num_key_value_heads'])
        subprocess.run([str(a.compile.resolve()),'--input',str(out/'decoder_layer.schedule.mlir'),'--input-stage','verified-schedule',
            '--output',str(binary),'--target-config',str(a.target_config.resolve()),
            '--sxm-architecture',a.sxm_architecture],check=True)
        if a.compile_only: return
        for name in ('execution_identity.json','resident.0.bin','resident.runtime.ftlpu'):
            (out/name).unlink(missing_ok=True)
        environment=os.environ.copy();environment['FTLPU_SESSION_PROGRESS']='1'
        environment['FTLPU_FILE_RUNNER_SXM_ARCHITECTURE']=a.sxm_architecture
        environment.pop('FTLPU_SESSION_LINK_ONLY',None);environment.pop('FTLPU_SESSION_STOP_CYCLE',None)
        with (out/'execution.log').open('w',encoding='utf-8') as log:
            subprocess.run([str(a.runner.resolve()),str(binary),str(out/'inputs.txt'),str(prefix),str(out/'runtime.pipeline.csv')],
                stdout=log,stderr=subprocess.STDOUT,env=environment,check=True)
        (out/'execution_identity.json').write_text(json.dumps(dict(
            compiler_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            runner_sha256=hashlib.sha256(a.runner.read_bytes()).hexdigest(),
            output_sha256=hashlib.sha256(Path(str(prefix)+'.0.bin').read_bytes()).hexdigest()),indent=2)+'\n')
    identity=json.loads((out/'execution_identity.json').read_text())
    assert identity['runner_sha256']==hashlib.sha256(a.runner.read_bytes()).hexdigest()
    assert identity['compiler_binary_sha256']==hashlib.sha256(binary.read_bytes()).hexdigest()
    assert identity['output_sha256']==hashlib.sha256(Path(str(prefix)+'.0.bin').read_bytes()).hexdigest()
    actual=(np.fromfile(str(prefix)+'.0.bin','<u2').astype(np.uint32)<<16).view(np.float32).reshape(x.shape)
    comparisons={name:metrics(actual,reference(x,w,config)) for name,w in [('same_w8a16_weights',quantized),('original_bf16_checkpoint',weights)]}
    error=comparisons['same_w8a16_weights']
    if error['nrmse']>.05 or error['cosine']<.999:
        raise AssertionError(f'same_w8a16_weights: {error}')
    comparisons['quantization_only']=metrics(reference(x,quantized,config),reference(x,weights,config))
    runtime_binary=Path(str(prefix)+'.runtime.ftlpu')
    exporter=a.runner.resolve().with_name('ftlpu_icu_program_export.exe' if sys.platform=='win32' else 'ftlpu_icu_program_export')
    cmd=[str(exporter),str(runtime_binary),str(out/'runtime_icu_programs'),'--compute-imem-segments']
    pre=Path(str(prefix)+'.pre_execution')
    if pre.exists():cmd+=['--pre-execution-dir',str(pre)]
    subprocess.run(cmd,check=True)
    log=(out/'execution.log').read_text();lines=[line for line in log.splitlines() if line.startswith('cycles=')]
    stats={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',lines[-1])} if lines else {}
    fifo_issues=0
    with (out/'runtime.pipeline.csv').open(newline='') as trace:
        for row in csv.DictReader(trace):
            if not row['resource'].startswith('SXM.'):
                continue
            if 'source=runtime' not in row['detail']:
                continue
            if not row['resource'].endswith('.Transpose') or 'architecture=fifo' not in row['detail']:
                raise AssertionError(f"unexpected SXM execution: {row}")
            fifo_issues+=int(re.search(r'issues=(\d+)',row['detail'])[1])
    if fifo_issues==0:
        raise AssertionError('full attention issued no FIFO transposes')
    summary=dict(status='passed',model='Qwen/Qwen3.5-0.8B',layer_index=a.layer,layer_type='full_attention',seq_len=len(x),
        sxm_architecture=a.sxm_architecture,
        hidden_size=config['hidden_size'],intermediate_size=config['intermediate_size'],query_heads=config['num_attention_heads'],
        kv_heads=config['num_key_value_heads'],head_dim=config['head_dim'],rotary_dim=int(config['head_dim']*.25),
        includes_ffn=True,attention_output_gate=True,qk_norm=True,synthetic_weights=False,program_count=1,runtime_run_calls=1,
        host_intermediate_transfers=0,arithmetic_backend='CModel ICU/FU',hardware_lowering='Kernel -> Plan -> Tensor -> Stream -> Schedule -> Command',
        input_source='official embedding rows 0..seq_len-1, isolated layer stimulus',checkpoint_provenance=provenance,
        compiler_binary_bytes=binary.stat().st_size,runtime_binary_bytes=runtime_binary.stat().st_size,
        execution_stats=stats,runtime_fifo_transpose_issues=fifo_issues,numerical_comparisons=comparisons,
        pass_limits=dict(reference='same_w8a16_weights',nrmse=.05,cosine=.999),
        original_bf16_comparison='reported separately; includes measured per-tensor INT8 quantization error')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
