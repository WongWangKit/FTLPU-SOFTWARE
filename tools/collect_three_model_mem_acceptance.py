"""Combine actual per-target receipts; pending/compile-only is never a pass."""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from run_mem_configuration_tests import CASES, ROOT
from run_three_model_mem_matrix import SCOPES


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):
    try:return json.loads(path.read_text(encoding='utf-8-sig'))
    except (FileNotFoundError,json.JSONDecodeError):return {}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seal',action='store_true',help='Require all passes and hash the complete execution artifacts')
    a=p.parse_args();base=ROOT/'results/mem_parameterization';report=base/'three_model_20_44'
    matrices=[(path,read(path)) for path in sorted(report.rglob('matrix.json'),
        key=lambda p:(p.parent.name=='final' or p.parent.name.startswith('final_v'),str(p)))]
    result=dict(updated_at=datetime.now(timezone.utc).isoformat(),units='MEM slices per hemisphere',
        sequence=dict(prefill=32,decode_current=1,decode_history=32),
        scope='Qwen3.5 linear/full decoder layers, GLM4 decoder layer, DeepSeek mHC and declared attention subgraphs; no complete MoE model',
        configurations={})
    # These four probes ran before the unified case entries existed. Their
    # own passing numerical summary and frozen toolchain are the evidence.
    standalone={('20','Q35-F-D'):'v82',('20','GLM-D'):'v83',
                ('20','DS-MHC-D'):'v87',('20','DS-SWA-D'):'v86'}
    direct={('20','DS-NORM-D'):'v83',('20','Q35-L-D'):'v91',('24','Q35-L-D'):'v91'}
    for n in range(20,45,4):
        cells=result['configurations'][str(n)]={}
        target=base/f'generated_config/ftlpu-lpu32-mem{n}.json'
        target_hash=digest(target)
        for case,(phase,scope) in SCOPES.items():
            directory=base/f'mem{n}'/CASES[case]
            cell=dict(status='pending',phase=phase,scope=scope,result_dir=str(directory))
            for path,matrix in matrices:
                evidence=matrix.get('configurations',{}).get(str(n),{}).get(case,{})
                if evidence.get('status','pending')!='pending':
                    if evidence.get('status') in ('passed','passed_existing'):
                        cell.pop('error',None)
                    cell.update(evidence,matrix=str(path))
            receipt_path=directory.parent/(case+'.run.json');receipt=read(receipt_path)
            summary=read(directory/'summary.json')
            matrix_name=Path(cell.get('matrix','')).parent.name
            final_cell=matrix_name=='final' or matrix_name.startswith('final_v')
            version=cell.get('version') if final_cell else direct.get((str(n),case),cell.get('version',cell.get('actual_version')))
            receipt_version=re.search(r'_v(\d+)$',receipt.get('toolchain',''))
            recent_receipt=receipt_version and int(receipt_version.group(1))>=80
            if recent_receipt and not final_cell:
                version='v'+receipt_version.group(1)
                cell['version']=version
            current_receipt=version and receipt.get('toolchain')==str(base/f'toolchain_mem{n}_{version}')
            if current_receipt and receipt.get('status') in ('running','failed','passed','interrupted'):
                cell.update(status=receipt['status'],receipt=str(receipt_path),toolchain=receipt.get('toolchain'))
                if receipt.get('target_sha256')!=target_hash:cell.update(status='stale_target')
            if not final_cell and not recent_receipt and (str(n),case) in standalone:
                version=standalone[(str(n),case)]
                cell.update(status='passed' if summary.get('status')=='passed' else summary.get('status','pending'),
                            toolchain=str(base/f'toolchain_mem{n}_{version}'),
                            evidence_type='standalone_actual_execution')
            if cell['status'] in ('passed','passed_existing'):
                expected=summary.get('target_sha256',summary.get('signatures',{}).get('target'))
                if summary.get('status')!='passed' or (expected and expected!=target_hash):
                    cell.update(status='invalid_summary')
                elif not (directory/'runtime.pipeline.csv').is_file() or not (directory/'runtime_icu_programs/index.csv').is_file():
                    cell.update(status='missing_execution_artifacts')
                else:
                    cell.update(status='passed',summary=str(directory/'summary.json'),
                        target_sha256=target_hash,summary_sha256=digest(directory/'summary.json'),
                        runtime_pipeline=str(directory/'runtime.pipeline.csv'),
                        runtime_icu_index=str(directory/'runtime_icu_programs/index.csv'))
                    expected_program=summary.get('program_sha256',summary.get('compiler_binary_sha256',summary.get('signatures',{}).get('program')))
                    program=directory/('decoder_layer.ftlpu' if case=='Q35-L' else 'program.ftlpu')
                    if expected_program and digest(program)!=expected_program:
                        cell.update(status='stale_program')
                    cell['numeric_result']={key:summary[key] for key in (
                        'metrics','max_abs_errors','new_kv','new_conv','history_bit_exact',
                        'pass_limits','limits','precision','execution_stats','runtime','timing') if key in summary}
                    stats=summary.get('execution_stats',summary.get('runtime',{}))
                    if int(stats.get('host_operations',-1))!=0:
                        cell.update(status='host_operations_not_verified')
                    if summary.get('state_source') and summary.get('state_sha256'):
                        if any(not (Path(summary['state_source'])/name).is_file()
                               or digest(Path(summary['state_source'])/name)!=value
                               for name,value in summary['state_sha256'].items()):
                            cell.update(status='stale_prefill_state')
                    state=summary.get('persistent_state')
                    if case=='DS-SWA-D' and isinstance(state,dict) and state.get('source'):
                        if not (Path(state['source'])/'actual.7.bin').is_file() or digest(Path(state['source'])/'actual.7.bin')!=state.get('sha256'):
                            cell.update(status='stale_prefill_state')
            cells[case]=cell
    all_cells=[c for row in result['configurations'].values() for c in row.values()]
    result['passed']=sum(c['status']=='passed' for c in all_cells);result['total']=len(all_cells)
    result['complete']=result['passed']==result['total']
    if a.seal:
        assert result['complete'],'cannot seal incomplete acceptance'
        assert all(c.get('compiler_validation') for c in all_cells),'final compiler validation required for every cell'
        versions={c.get('version') for c in all_cells}
        assert len(versions)==1 and None not in versions,'all cells must validate one final compiler generation'
        result['final_compiler_version']=next(iter(versions))
        result['validation_tools']={str(path.relative_to(ROOT)):digest(path) for path in (
            ROOT/'tools/run_mem_configuration_tests.py',ROOT/'tools/run_three_model_mem_matrix.py',
            ROOT/'tools/finalize_three_model_mem_matrix.py',
            ROOT/'tools/check_mem_compiler_equivalence.py',Path(__file__).resolve())}
        sys.path.insert(0,str(ROOT/'compiler/tests'))
        from deepseek_v41_qkv_norm_test import trace_times
        for cell in all_cells:
            directory=Path(cell['result_dir'])
            cell['numeric_result']['timing']=trace_times(directory/'runtime.pipeline.csv')
            proof=cell['compiler_validation']
            if proof!='actual_execution_with_final_tools':
                evidence=read(Path(proof))
                program=directory/('decoder_layer.ftlpu' if (directory/'decoder_layer.ftlpu').exists() else 'program.ftlpu')
                assert evidence.get('equivalent') and evidence['source_program_sha256']==digest(program)
                assert evidence['source_summary_sha256']==digest(directory/'summary.json')
                assert evidence['target_sha256']==cell['target_sha256']
                inputs=[Path(s.strip()) for s in (directory/'inputs.txt').read_text().splitlines() if s.strip()]
                assert evidence['input_sha256']==[digest(p) for p in inputs]
                cell['compiler_proof_sha256']=digest(Path(proof))
            paths=set(directory.glob('*.bin'))|set(directory.glob('*.ftlpu'))
            paths|={directory/'summary.json',directory/'runtime.pipeline.csv'}
            paths.update((directory/'runtime_icu_programs').rglob('*.csv'))
            cell['artifacts']={str(path.relative_to(ROOT)):digest(path) for path in sorted(paths)}
        result['sealed']=True
    (report/'acceptance.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    lines=['# 三模型 MEM 配置数值验收','',f"实际通过 **{result['passed']} / {result['total']}** 项。",
        '', '每半球 20/24/28/32/36/40/44 slices；每组 4 slices。Prefill seq32；decode 为当前 1 token，状态型测试接同配置实际 prefill 的非零历史。',
        'Qwen3.5/GLM4 为已声明完整 decoder 层；DeepSeek 为已声明 mHC、attention 子图，未覆盖完整 MoE decoder。',
        '', '| 测试 | 阶段 | '+' | '.join(map(str,range(20,45,4)))+' |','|---|---|'+'---|'*7]
    for case,(phase,_) in SCOPES.items():
        entries=[]
        for n in range(20,45,4):
            status=result['configurations'][str(n)][case]['status']
            entries.append(f'[{status}](../mem{n}/{CASES[case]}/summary.json)' if status=='passed' else status)
        lines.append('| '+case+' | '+phase+' | '+' | '.join(entries)+' |')
    lines+=['','Q35-L / Q35-F-PLANAR：Qwen3.5-0.8B 的 layer0 linear / layer3 full-attention 完整 decoder 层；GLM-P-PLANAR：GLM-4-9B layer0 完整 decoder 层。',
            'DS-MHC / DS-NORM / DS-SWA：DeepSeek-V4.1-Flash-1017 的 mHC、attention 输入/Norm/QKV、连接的 QKV/Norm/RoPE/SWA 子图；后缀 D 表示对应单 token decode。',
            'Qwen/GLM 沿用 W8 权重策略；DeepSeek 投影使用原始 E4M3FN 权重与 E8M0 block32 scale。具体精度、阈值和输出误差见各格数值 summary。',
            '', '`passed` 才表示数值和实际运行产物齐全；其他状态均未完成验收。',
            '每格的工具链、回执、数值 summary、runtime pipeline 和实际 ICU program 路径见 [acceptance.json](acceptance.json)。']
    if result.get('sealed'):
        lines+=['',f"最终编译器：`{result['final_compiler_version']}`。84 项均完成同版本验证，实际执行产物 SHA-256 已封存于 acceptance.json。"]
    (report/'acceptance.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=result['passed'],total=result['total'],complete=result['complete'])))


if __name__=='__main__':main()
