"""Run the always-active text expert on the actual pre-MoE hidden states."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from deepseek_v41_indexer_test import execute
from deepseek_v41_qkv_reference import REVISION, project_bf16_activation, tensor
from deepseek_v41_routed_expert_test import emit_clamped_swiglu
from deepseek_v41_swa_test import Model
from import_deepseek_v41_layer0_qkv import pinned_config
from import_hf_decoder_layer import bf16, read_bf16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input-run', 'output-dir', 'build-dir', 'target-config'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    source = json.loads((args.input_run/'summary.json').read_text())
    directory = out/'weights'
    manifest = json.loads((directory/'provenance.json').read_text())
    layer = manifest['layer']
    assert manifest['revision']==REVISION and manifest['shared']
    assert source['status']=='passed' and source['layer']==layer
    assert list(source['outputs'])[0]=='moe_input'
    tokens, hidden = source['outputs']['moe_input']
    cfg = json.loads(pinned_config())['text_config']
    width, limit = cfg['moe_intermediate_size'], cfg['swiglu_limit']
    assert hidden==cfg['hidden_size'] and tokens==32 and cfg['n_shared_experts']==1 and limit>0
    target_hash = hashlib.sha256(args.target_config.read_bytes()).hexdigest()
    source_hashes = json.loads((args.input_run/'compile_manifest.json').read_text())['signatures']
    assert target_hash in {v for k,v in source_hashes.items() if Path(k).name=='target_config.json'}
    path = args.input_run/'actual.0.bin'
    x = read_bf16(path,(hidden,tokens)).T.copy()
    model=Model(out,False)
    model.input('x',x)
    gold={}
    weights={}
    def project(name,role,operand,value,n):
        k=value.shape[1]
        suffix='layers.'+str(layer)+'.ffn.shared_experts.'+role+'.'
        for field in ('weight','scale'):
            assert manifest['tensors'][role+'.'+field]['name']==suffix+field
        w=tensor(directory,manifest,role+'.weight','F8_E4M3',(n,k))
        scale=tensor(directory,manifest,role+'.scale','F8_E8M0',(n//32,k//32))
        model.input(role,w,'f8E4M3FN')
        model.input(role+'_scale',scale,'f8E8M0FNU')
        model.projection(name,operand,role,role+'_scale',tokens,n)
        gold[name]=project_bf16_activation(value,w,scale)
        weights[role]=(w,scale)
    project('gate','w1','x',x,width)
    project('up','w3','x',x,width)
    emit_clamped_swiglu(model,(tokens,width),limit)
    gate=np.minimum(gold['gate'],limit)
    gold['swiglu']=bf16(gate/(1+np.exp(-gate))*np.clip(gold['up'],-limit,limit))
    project('down','w2','swiglu',gold['swiglu'],hidden)
    record,actual=execute(args,model,list(gold),gold,dict.fromkeys(gold,'bf16'),
        'Shared expert from real pre-MoE hidden states to the shared branch contribution',
        dict(layer=layer,tokens=tokens,input_source=str(path.resolve()),input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             precision='Official E4M3/E8M0 projections, BF16 activation, FP32 accumulation',
             limits=dict(gate_up_local_mismatch=0,down_local_mismatch=0,relative_l2=.003)),export_columns=False)
    try:
        for name in ('gate','up'):
            np.testing.assert_array_equal(actual[name],gold[name])
        for name in ('swiglu','down'):
            assert record['metrics'][name]['finite'] and record['metrics'][name]['relative_l2']<=.003
        local=project_bf16_activation(actual['swiglu'],*weights['w2'])
        np.testing.assert_array_equal(actual['down'],local)
        record.update(status='passed',gate_up_mismatches=0,local_down_mismatches=0)
    except Exception as error:
        record.update(status='failed',error=str(error))
        raise
    finally:
        (out/'summary.json').write_text(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
