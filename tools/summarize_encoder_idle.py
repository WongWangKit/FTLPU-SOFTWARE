"""Summarize audited encoder traces in pipeline-viewer coordinates."""
import argparse
import csv
import gzip
import json
import re
from collections import Counter
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEAK_MAC = 2 * 32 * 32
VIEWER = 'http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/'
PATTERN = re.compile(r'ftlpu\.kernel\.(block_fp8_projection|matmul|hc_mixes|csa_compressor|dense_attention|indexer_scores)\b')
TIMELINE = re.compile(r'ftlpu\.schedule\.timeline \{end = (\d+) : i64, name = "(mem_materialize\.[^"]+)", start = (\d+)')


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def kernel_matrices(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            match = PATTERN.search(line)
            if not match:
                continue
            kind = match[1]
            name = line.strip().partition('=')[0].strip()
            signature = line.rsplit(' : (', 1)[-1]
            tensors = [tuple(map(int, v.split('x'))) for v in
                       re.findall(r'tensor<((?:\d+x)*\d+)x(?:bf16|f32|f8\w+)>', signature)]
            if kind in ('block_fp8_projection', 'hc_mixes', 'csa_compressor'):
                for i in ([1, 2] if kind == 'csa_compressor' else [1]):
                    n,k = tensors[i]
                    yield name + (f'[{i}]' if kind == 'csa_compressor' else ''), kind, tensors[0][0], n, k
            elif kind == 'matmul':
                dims = dict(re.findall(r'\b([mnk])\s*=\s*(\d+)', line))
                yield name, kind, int(dims['m']), int(dims['n']), int(dims['k'])
            elif kind == 'indexer_scores':
                queries, heads, width = tensors[0]
                yield name, kind, queries * heads, tensors[1][0], width
            else:
                batch, queries, heads, width = tensors[0]
                keys = tensors[1][1]
                if re.search(r'causal\s*=\s*true', line):
                    pos = int(re.search(r'query_position\s*=\s*(\d+)', line)[1])
                    window = re.search(r'(?:sliding_window|attention_window)\s*=\s*(\d+)', line)
                    window = int(window[1]) if window else keys
                    pairs = sum(max(0, min(keys, pos+i+1)-max(0, pos+i+1-window)) for i in range(queries))
                else:
                    pairs = queries*keys
                for op in ('QK', 'PV'):
                    yield name+'.'+op, kind, batch*heads, pairs, width


def stage_matrices(folder):
    ir = folder/'kernel.mlir'
    if ir.is_file():
        yield from kernel_matrices(ir)
        return
    # Indexed prefill executes one separately compiled attention per query. The
    # address check records the total number of *real* selected window/global rows.
    info = json.loads((folder/'summary.json').read_bytes())
    check = info.get('address_check', {})
    if 'requested_rows' in check and info.get('runtime', {}).get('queries') == info.get('tokens'):
        if not check['passed']:
            raise ValueError(f'KV address validation failed at {folder}')
        for op in ('QK', 'PV'):
            yield op, 'selected_attention', info['heads'], check['requested_rows'], info['width']


def stage_copies(folder):
    schedule = folder/'decoder_layer.schedule.mlir'
    if schedule.is_file():
        with schedule.open(encoding='utf-8') as stream:
            for line in stream:
                if 'mem_materialize.' in line:
                    match = TIMELINE.search(line)
                    if match:
                        end, op, start = match.groups()
                        yield op, int(start), int(end)


def gap_index(report, trace):
    source = trace.relative_to(ROOT).as_posix()
    with gzip.open(report.parent/'idle_intervals.csv.gz', 'rt', newline='') as stream:
        key = lambda r: (r['stage'], int(r['gap_start']), int(r['gap_end_exclusive']))
        for (stage, start, end), rows in groupby(csv.DictReader(stream), key):
            counts = Counter()
            for row in rows:
                counts[row['primary_evidence']] += int(row['cycles'])
            if sum(counts.values()) != end-start:
                raise ValueError(f'Incomplete gap at {trace}:{start}')
            yield dict(case=report.parent.name, stage=stage, start=start, end_exclusive=end,
                       cycles=end-start, dominant=max(counts, key=counts.get),
                       evidence_cycles=' '.join(f'{k}={n}' for k,n in counts.most_common()),
                       pipeline=f'{VIEWER}{source}&start={start}&end={end}')


def summarize(root):
    cases, stages, matrices, copies, sources, gaps = [], [], [], [], [], []
    reports = sorted(root.glob('L*/audit.json'), key=lambda p: (int(p.parent.name.split('_')[0][1:]), 'prefill' not in p.parent.name, p.parent.name))
    for report in reports:
        info = json.loads(report.read_bytes())
        trace = Path(info['source'])
        folder = trace.parent
        accepted = json.loads((folder/'summary.json').read_bytes())
        utilization = json.loads((folder/'fu_utilization.json').read_bytes())
        steps = info['stages']
        case = report.parent.name
        gaps.extend(gap_index(report, trace))
        case_ops = 0
        for s in steps:
            stage = s['stage']
            stage_fu = utilization if stage=='program' else utilization['stages'][stage]
            no_page_wait = stage_fu['compute_window']
            program_dir = folder if stage == 'program' else Path(accepted['icu'][stage]).parent
            ident = dict(case=case, stage=stage)
            stages.append(dict(**ident, start=s['start'], ready=s['output_ready'], end=s['end'],
                               cold=s['cold'], idle=s['idle'], mxm_compute=s['mxm'], vxm_useful=s['vxm'],
                               invocation_excl_pagewait=no_page_wait['cycles'], mxm_excl_pagewait=no_page_wait['mxm'],
                               vxm_excl_pagewait=no_page_wait['vxm'], **s['by_evidence']))
            sources.append(dict(**ident, icu=str(program_dir/'runtime_icu_programs'), graph=str(program_dir/'graph_plan.json')))
            for name, kind, m, n, k in stage_matrices(program_dir):
                mac = m*n*k
                case_ops += mac
                matrices.append(dict(**ident, op=name, kind=kind, M=m, N=n, K=k, logical_MAC=mac,
                                     stage_input_to_ready=s['cold'], stage_peak_share=mac/(PEAK_MAC*s['cold'])))
            for name, a, b in stage_copies(program_dir):
                copies.append(dict(**ident, producer=name.removeprefix('mem_materialize.'),
                                   logical_start=a, logical_end=b, logical_duration=b-a))
        cold = sum(s['cold'] for s in steps)
        idle = sum(s['idle'] for s in steps)
        readback = sum(s['readback'] for s in steps)
        whole = steps[-1]['output_ready']
        assert whole == cold + readback - steps[-1]['readback']
        mxm = sum(s['mxm']*s['cold'] for s in steps)
        vxm = sum(s['vxm']*s['cold'] for s in steps)
        cases.append(dict(case=case, cold=cold, idle=idle, idle_pct=idle/cold, mxm_compute=mxm/cold,
                          vxm_useful=vxm/cold, readback=readback, stage_idle_intervals=sum(s['gaps'] for s in steps),
                          **{key:sum(s['by_evidence'][key] for s in steps) for key in steps[0]['by_evidence']},
                          last_output_ready=whole, intermediate_readbacks=whole-cold, final_readback=steps[-1]['readback'],
                          end_to_end_idle=idle+whole-cold, end_to_end_mxm=mxm/whole, end_to_end_vxm=vxm/whole,
                          mapped_logical_MAC=case_ops, mapped_MAC_share=case_ops/(PEAK_MAC*whole),
                          invocation_excl_pagewait=utilization['compute_window']['cycles'],
                          mxm_excl_pagewait=utilization['compute_window']['mxm'],
                          vxm_excl_pagewait=utilization['compute_window']['vxm']))
    gaps.sort(key=lambda row: (row['dominant']=='output_readback', -row['cycles']))
    for name, rows in [('cases',cases), ('stages',stages), ('matrix_shapes',matrices), ('icu_sources',sources),
                       ('static_materializations',copies), ('gaps',gaps)]:
        write_csv(root/(name+'.csv'), rows)
    return cases


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audits', type=Path)
    args = parser.parse_args()
    print(f'{len(summarize(args.audits))} cases summarized')
