"""Exercise the L2 CSA owner -> L3 reuse boundary across a 127-token cold prompt and three steps."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def save_report(path, record):
    pending = path.with_suffix('.json.tmp')
    pending.write_text(json.dumps(record, indent=2) + '\n')
    pending.replace(path)


def wait_for_producers(edge, position, timeout):
    deadline = time.monotonic() + timeout
    for name in ('l2_indexer', 'l3_qkv'):
        report = edge / name / 'handoff.json'
        while True:
            try:
                record = json.loads(report.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                record = {}
            if any(item['position'] == position for item in record.get('stages', [])):
                break
            if record.get('status') == 'failed':
                raise ValueError(f'{name} failed at position {record.get("position")}: {record.get("error")}')
            if time.monotonic() >= deadline:
                raise TimeoutError(f'No accepted {name} handoff for position {position} in {timeout}s')
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--part', choices=('l2_indexer','l3_qkv','l3_core'), required=True)
    parser.add_argument('--resume', action='store_true', help='Keep previously accepted stages in this handoff and retry the first incomplete stage')
    parser.add_argument('--producer-timeout', type=int, default=0,
                        help='Wait up to this many seconds per L3 consumer for its two accepted upstream stages')
    args = parser.parse_args()
    if args.producer_timeout < 0 or (args.producer_timeout and args.part != 'l3_core'):
        parser.error('--producer-timeout applies only to l3_core and must be nonnegative')
    root = args.results.resolve()
    edge = root/'deepseek_v41_flash_encoder_127x'
    owner = edge/'l2_global_kv'
    proof = json.loads((owner/'handoff.json').read_text())
    assert proof['status']=='passed' and [s['position'] for s in proof['stages']]==[0,127,128,129]
    weights = root/'deepseek_v41_flash_layer3_attn_prefill'/'weights'
    common = ['--build-dir', args.build_dir.resolve(), '--target-config',
              root/'deepseek_v41_flash_layer2_compressor_prefill'/'target_config.json']
    part = edge/args.part
    part.mkdir(exist_ok=True)
    report = part/'handoff.json'
    saved = json.loads(report.read_text()).get('stages',[]) if args.resume and report.is_file() else []
    completed = {item['position']:item for item in saved}
    stages = []
    previous = None
    for position in (0,127,128,129):
        tag = f'pos{position}'
        folder = part/tag
        folder.mkdir(exist_ok=True)
        if args.part=='l2_indexer':
            script = 'indexer_test'
            options = ['--weights',root/'deepseek_v41_flash_layer2_indexer_prefill'/'weights',
                       '--compressor',owner/tag]
            if previous:
                options += ['--previous-indexer', previous]
        elif args.part=='l3_qkv':
            script = 'layer2_qkv_test'
            options = ['--weights', weights]
            options += ['--previous-qkv',previous] if previous else ['--tokens','127','--export-window-cache']
        else:
            script = 'sparse_attention_test'
            options = ['--fixture','layer-reuse','--consumer-weights',weights,'--global-kv',owner/tag,
                       '--qkv-run',edge/'l3_qkv'/tag,'--indexer',edge/'l2_indexer'/tag]
            if position==0:
                options.append('--last-query')
        cmd = [sys.executable,Path(__file__).with_name('deepseek_v41_'+script+'.py'),
               *common,*options,'--output-dir',folder]
        record = dict(part=args.part, status='running', position=position, stages=stages)
        if position not in completed:
            save_report(report,record)
        try:
            if args.producer_timeout:
                wait_for_producers(edge,position,args.producer_timeout)
            if position in completed:
                summary=json.loads((folder/'summary.json').read_text())
                assert (summary['status']=='passed' and summary['raw_macro']
                        and (summary.get('target_sha256') or summary.get('signatures',{}).get('target'))
                            ==hashlib.sha256(Path(common[-1]).read_bytes()).hexdigest()
                        and completed[position]['pipeline']==str(folder/'runtime.pipeline.csv')
                        and (folder/'runtime.pipeline.csv').is_file()
                        and (folder/'runtime_icu_programs').is_dir())
                assert summary.get('command')==list(map(str,cmd))
                if '--weights' in options:
                    weight_dir=Path(options[options.index('--weights')+1])
                    assert summary['weight_manifest']==hashlib.sha256((weight_dir/'provenance.json').read_bytes()).hexdigest()
                if args.part=='l2_indexer':
                    key=Path(summary['key_source'])
                    assert hashlib.sha256(key.read_bytes()).hexdigest()==summary['key_input_sha256']
                    assert (folder/'x.bin').read_bytes()==(owner/tag/'x.bin').read_bytes()
            else:
                with (folder/'test.log').open('w') as log:
                    subprocess.run(list(map(str,cmd)),check=True,stdout=log,stderr=subprocess.STDOUT)
            summary = json.loads((folder/'summary.json').read_text())
            assert summary['status']=='passed' and summary['raw_macro']
            if args.part=='l3_qkv' and previous:
                assert (folder/'previous_window.bin').read_bytes()==(previous/'actual.2.bin').read_bytes()
            if args.part=='l2_indexer' and previous:
                assert summary['index_history_bit_exact']
            if args.part=='l3_core':
                assert summary['address_check']['passed'] and summary['global_kv_owner']==2
                assert summary['position']==(126 if position==0 else position) and summary['heads']==64
            subprocess.run([sys.executable,Path(__file__).resolve().parents[2]/'tools/lpu32_trace_utilization.py',folder],check=True)
            stages.append(dict(position=position, utilization=json.loads((folder/'fu_utilization.json').read_text()),
                               pipeline=str(folder/'runtime.pipeline.csv'),icu=str(folder/'runtime_icu_programs')))
        except Exception as err:
            record.update(status='failed',error=str(err))
            save_report(report,record)
            raise
        previous=folder
    cycles=sum(s['utilization']['period_cycles'] for s in stages)
    usage={u:sum(s['utilization'][u]*s['utilization']['period_cycles'] for s in stages)/cycles for u in ('mxm','vxm')}
    save_report(report,dict(part=args.part,status='passed',stages=stages,period_cycles=cycles,**usage))


if __name__=='__main__':
    main()
