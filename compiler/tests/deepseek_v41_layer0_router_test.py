"""Text router scoring from real pre-MoE outputs, checked against the official equation."""
from device_target import sxm_architecture
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
from deepseek_v41_swa_test import Model
from deepseek_v41_qkv_norm_test import run, trace_times
from import_hf_decoder_layer import read_bf16
from import_deepseek_v41_layer0_qkv import REVISION, pinned_config

repo = Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--layer',type=int,default=0)
parser.add_argument('--input-run',type=Path,help='Accepted pre-MoE run supplying the actual 32-token result')
parser.add_argument('--output-dir',type=Path,help='Result directory for a separate decode run')
parser.add_argument('--model-config',type=Path,help='Locally staged pinned checkpoint config')
parser.add_argument('--target-config',type=Path)
parser.add_argument('--routing-build',type=Path,help='Build containing the matching native RCU runner and exporter')
parser.add_argument('--build-dir',type=Path,default=repo/'build-ftlpu-vs2026-direct')
args=parser.parse_args()
baseline = repo / f'results/deepseek_v41_flash_layer{args.layer}_router_prefill'
weight_dir=baseline/'weights'
out=args.output_dir.resolve() if args.output_dir else baseline
out.mkdir(parents=True,exist_ok=True)
upstream = args.input_run.resolve() if args.input_run else repo / f'results/deepseek_v41_flash_layer{args.layer}_pre_moe_prefill'
build = args.build_dir.resolve()
config = json.loads(args.model_config.read_text() if args.model_config else pinned_config())['text_config']
manifest = json.loads((weight_dir/'provenance.json').read_text())
assert manifest['revision'] == REVISION and manifest['layer'] == args.layer
assert (config['scoring_func'], config['num_experts_per_tok'], config['norm_topk_prob'],
        config.get('gate_temp', 1.)) == ('sqrtsoftplus', 6, True, 1.)
for role,entry in manifest['tensors'].items():
    assert entry['name']==f'layers.{args.layer}.ffn.gate.{role}'
    assert hashlib.sha256((weight_dir/entry['file']).read_bytes()).hexdigest() == entry['sha256']
previous = json.loads((upstream/'summary.json').read_text())
assert previous.get('layer',0)==args.layer and previous['status'] == 'passed' and next(iter(previous['outputs'])) == 'moe_input'
if previous.get('batch',1)>1 and args.output_dir is None:
    parser.error('supply --output-dir for decode to preserve the prefill evidence')
x = read_bf16(upstream/'actual.0.bin', (5120,32)).T.copy()
w = read_bf16(weight_dir/'weight.bin', (384,5120))
bias = np.fromfile(weight_dir/'bias.bin', '<f4')
logits = x.astype('f8') @ w.astype('f8').T
raw = np.sqrt(np.logaddexp(0, logits))
choice = raw + bias
ids = np.argsort(-choice, axis=1, kind='stable')[:, :6]
scores = np.take_along_axis(raw, ids, axis=1)
weights = scores / (scores.sum(axis=1, keepdims=True) + 1e-20) * config['routed_scaling_factor']
np.savez(out/'reference.npz', logits=logits, raw=raw, choice=choice, ids=ids, weights=weights)
model = Model(out)
model.input('hidden', x)
model.input('router_matrix', w.T.copy())
shape = (32,384)
model.input('choice_bias', np.broadcast_to(bias,shape).copy(), 'f32')
model.op('logits','matmul',['hidden','router_matrix'],shape,
         'm=32:i64,n=384:i64,k=5120:i64,unit="MXM",rhs_scale=1.0:f32,mxm_precision="bf16"', 'f32',True)
def alu(name, kind, lhs, rhs=None):
    return model.op(name,'vector_alu',[lhs,rhs or lhs],shape,
                    f'kind="{kind}",use_immediate={str(rhs is None).lower()},immediate=0.0:f32,reduce=false','f32')
alu('raw','sqrtsoftplus','logits')
alu('choice','add','raw','choice_bias')
model.write(['logits','raw','choice'])
target = args.target_config or (upstream/'target_config.json' if args.layer else
          repo/'results/deepseek_v41_flash_layer0_attention_mhc_prefill/target_config.json')
if args.target_config:
    signatures=json.loads((upstream/'compile_manifest.json').read_text())['signatures']
    assert hashlib.sha256(target.read_bytes()).hexdigest() in {
        digest for path,digest in signatures.items() if Path(path).name=='target_config.json'}
env = {k:v for k,v in os.environ.items() if not k.startswith('FTLPU_')}
env.update(FTLPU_FILE_RUNNER_MODEL_SESSION='1',FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture(target))
def execute(stage):
    compiler = Path(os.environ.get('ROUTER_TEST_COMPILER', build/'compiler/ftlpu-compile.exe'))
    run([compiler,'--input',stage/'kernel.mlir','--input-stage','kernel',
         '--target-config',target,'--icu-compression','raw-macro','--mxm-execution','ws','--output',stage/'program.ftlpu'],stage/'compile.log',env)
    run([build/'runtime/compiled_stage_file_runner.exe',stage/'program.ftlpu',stage/'inputs.txt',stage/'actual',stage/'runtime.pipeline.csv'],stage/'execution.log',env)
    run([build/'runtime/ftlpu_icu_program_export.exe',stage/'actual.runtime.ftlpu',stage/'runtime_icu_programs','--pre-execution-dir',stage/'actual.pre_execution','--compute-imem-segments'],stage/'export.log',env)

execute(out)
score_errors = {}
for i, reference in enumerate((logits,raw,choice)):
    observed = np.fromfile(out/f'actual.{i}.bin','<f4').reshape(shape)
    np.testing.assert_allclose(observed,reference,atol=1.e-4,rtol=1.e-4)
    score_errors[['logits','raw','choice'][i]] = float(np.max(np.abs(observed-reference)))

select = out/'select'
routing_build = (args.routing_build or build).resolve()
selector = routing_build/'runtime/routing_select_file_runner.exe'
rcu_exporter = routing_build/'runtime/ftlpu_icu_program_export.exe'
run([selector,'32','384','6',out/'actual.2.bin',out/'actual.1.bin',select],out/'select.log',env)
run([rcu_exporter,select/'program.ftlpu',select/'runtime_icu_programs'],
    select/'export.log',env)
actual_ids = np.fromfile(select/'ids.u32','<u4').reshape(32,6)
np.testing.assert_array_equal(actual_ids,ids)
selected = np.fromfile(select/'selected.f32','<f4').reshape(32,6)
np.testing.assert_array_equal(selected, np.take_along_axis(np.fromfile(out/'actual.1.bin','<f4').reshape(shape),actual_ids,axis=1))
norm = out/'normalize'
norm.mkdir(exist_ok=True)
m = Model(norm)
m.input('selected',selected.T.copy(),'f32')
def vector(name,kind,lhs,rhs=None,imm=0.,reduce=False,rows=1):
    reduction=',reduction_axis=0:i64,reduction_kind="add"' if reduce else ''
    return m.op(name,'vector_alu',[lhs,rhs or lhs],(rows,32),
                f'kind="{kind}",use_immediate={str(rhs is None).lower()},immediate={imm:.9e}:f32,reduce={str(reduce).lower()}'+reduction,'f32')
vector('sum','multiply','selected',imm=1.,reduce=True)
vector('denominator','add','sum',imm=1e-20)
vector('seed','reciprocal','denominator')
vector('product','multiply','denominator','seed')
vector('negative','negate','product')
vector('correction','add','negative',imm=2.)
vector('inverse','multiply','seed','correction')
vector('normalized','multiply','selected','inverse',rows=6)
vector('weight','multiply','normalized',imm=config['routed_scaling_factor'],rows=6)
m.write(['weight'])
execute(norm)
actual_weights = np.fromfile(norm/'actual.0.bin','<f4').reshape(6,32).T
np.testing.assert_allclose(actual_weights,weights,atol=1.e-4,rtol=1.e-4)
def runtime_stats(directory):
    stats=dict(re.findall(r'(\w+)=(\d+)',(directory/'execution.log').read_text().splitlines()[-1]))
    assert int(stats['host_operations'])==0
    return stats
with (select/'runtime.pipeline.csv').open(newline='') as stream:
    commands = [row for row in csv.DictReader(stream) if row['resource']=='RCU.Execute']
assert len(commands)==1 and 'ROUTE_SELECT' in commands[0]['detail']
rcu = commands[0]
with (select/'runtime_icu_programs/rcu.icu.csv').open() as stream:
    exported=list(csv.DictReader(line for line in stream if not line.startswith('#')))
assert len(exported)==1 and exported[0]['opcode']=='ROUTE_SELECT'
combined=out/'combined'
combined.mkdir(exist_ok=True)
intervals={}
offset=0
with (combined/'runtime.pipeline.csv').open('w',newline='') as dest:
    for stage,directory in [('scoring',out),('selection',select),('normalization',norm)]:
        end=offset
        with (directory/'runtime.pipeline.csv').open(newline='') as stream:
            trace=csv.DictReader(stream)
            if not offset:
                writer=csv.DictWriter(dest,fieldnames=trace.fieldnames)
                writer.writeheader()
            for event in trace:
                for key in ('start','end'):
                    event[key]=int(event[key])+offset
                last=event['end']+sum((int(event[k+'_count'])-1)*int(event[k+'_interval']) for k in ('outer','inner'))
                end=max(last,end)
                event['detail']+=' stage='+stage
                writer.writerow(event)
        assert end>offset
        intervals[stage]=[offset,end]
        offset=end
(out/'summary.json').write_text(json.dumps(dict(status='passed',revision=REVISION,sequence=previous.get('sequence',32),batch=previous.get('batch',1),layer=args.layer,
    encoding='raw-macro scoring and normalization; native RCU ROUTE_SELECT',combined_stage_intervals=intervals,
    rcu_tools={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (selector,rcu_exporter)},
    device_stats={stage:runtime_stats(directory) for stage,directory in [('scoring',out),('normalization',norm)]},
    precision='BF16 activation and official BF16 router weight; FP32 logits, bias and routing weights',
    weight_error=dict(relative_l2=float(np.linalg.norm(actual_weights-weights)/np.linalg.norm(weights)),
                      cosine=float(np.sum(actual_weights.astype('f8')*weights)/(np.linalg.norm(actual_weights.astype('f8'))*np.linalg.norm(weights)))),
    input_source=str(upstream/'actual.0.bin'),input_sha256=hashlib.sha256((upstream/'actual.0.bin').read_bytes()).hexdigest(),
    experts=384,k=6,matched_ids=int((ids==actual_ids).sum()),
    score_max_abs=score_errors,
    timing=dict(scoring=trace_times(out/'runtime.pipeline.csv'),
                selection=dict(execution_cycles=int(rcu['end'])-int(rcu['start']),
                               excludes_host_sram_setup_and_readback=True),
                normalization=trace_times(norm/'runtime.pipeline.csv')),
    max_weight_abs=float(np.max(np.abs(weights-actual_weights))),
    scope='Three isolated device programs, score/selection/normalization tensors passed through files'),indent=2))
