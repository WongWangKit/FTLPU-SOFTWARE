"""Pipeline Viewer CSV from a MAX raw-macro ICU export. Static, no simulation."""
import csv
import re
from pathlib import Path

from h3_qk_static_trace import (audit_shared_pages, direct_programs, page_epochs, read_plan,
                                page_windows, page_guard, physical_trains, rows, graph_plan, text_file)
from h3_strict_columns import dual_heads, dual_label, dual_lane, replayed_exponents


def export(path, output):
    icu = path / 'icu'
    trace = text_file(path / 'decoder_layer.schedule.mlir')
    graph = graph_plan(path)
    limit = 1 + int(re.search(r'# max_cycle=(\d+)', (icu/'sxm_transpose_E.icu.csv').read_text())[1])
    events = []

    def emit(a, b, name, detail, n=1, ii=0, stride=0, outer=1, period=0, dy=0):
        end = b+(n-1)*ii+(outer-1)*period
        if not 0 <= a < b <= end <= limit:
            raise ValueError((name, a, end, limit))
        events.append((a, b, name, detail+' source=static',
                       'repeat2d' if outer > 1 else 'repeat' if n > 1 else 'single',
                       n, ii, stride, outer, period, dy, 0, 'mem_address' if name.startswith('MEM.') else 'none', 0))

    names = {}
    _, shared = dual_heads(graph["nodes"])
    replay = replayed_exponents(shared)
    for node in graph['nodes']:
        if 'nominal_start' in node:
            names.setdefault(node['nominal_start'], []).append(node['name'])
    # Several raw BF16 trains now occupy the same time interval.
    # Pair a run with its assigned unit, never just its wall-clock span.
    units = ('E0', 'E1', 'W0', 'W1')
    assigned = {node['name']: units[node['mxm_unit']] for node in graph['nodes'] if 'mxm_unit' in node}
    periods = []
    pages = page_windows(trace)
    epochs = page_epochs(pages)
    owners = {}
    direct = {}
    for name, (u, _, ld, cp, be) in direct_programs(graph, physical_trains(icu, pages)).items():
        for stream, cmd in (("load", ld), ("dequant", ld), ("compute", cp), ("backend", be)):
            direct[u, stream, int(cmd["start"])] = (name, ld["effective_weight_buffer"])
    if len(epochs) != len(pages) or page_guard() == 1:
        # Verify both sets of bank reads before attributing an epoch's
        # parameter, load, dequant, compute and backend to one binding.
        if page_guard() == 1:
            # Rebuild column times and the complete source image before
            # publishing an edge marker rather than a 99-cycle guard.
            read_plan(path, icu, full=True, strict_columns=True)
        else:
            audit_shared_pages(path, icu, pages)
        for u, p, ld, cp, be in physical_trains(icu, pages):
            if be["backend_op"] == "DirectOut":
                continue
            t = int(ld["start"])
            for stream, edge in (("parameter", t-1), ("load", t), ("dequant", t),
                                 ("compute", int(cp["start"])), ("backend", int(be["start"]))):
                owners[u, stream, edge] = pages[p][2]
    banks = {f"binding {x['binding']}": x["bank"] for x in graph["weight_page_placements"]}
    projection = {f"binding {x['binding']}": graph["nodes"][x["consumer_node"]]["name"]
                  for x in graph["weight_page_placements"]}
    for a, b, members in epochs:
        titles = [f"c2c.window.binding:{x.split()[1]}.page:0 bank={banks[x]}"
                  for x in members.split(" + ")]
        emit(a, b, 'ICU.PageHold' if page_guard() == 1 else 'ICU.PageGuard', ' + '.join(titles))
    for end, title, start in re.findall(r'end = (\d+) : i64, name = "([^"]+)", start = (\d+) : i64', trace):
        a, b = int(start), int(end)
        if title.endswith(('.qk0', '.pv', '.linear_projection')) and not title.startswith(('imem.', 'mem_')):
            periods.append((a, b, title))

    for x in rows(icu/'native_mxm_runs.csv'):
        unit, a, count, ii = (int(x[k]) for k in ('unit', 'start', 'count', 'interval'))
        binding = owners.get((unit, x['stream'], a))
        unit = ('E0', 'E1', 'W0', 'W1')[unit]
        op = x['stream'].capitalize()
        raw = direct.get((units.index(unit), x["stream"], a))
        label = ' '.join(title for start, end, title in periods
                         if start <= a < end and title not in assigned)
        buf = x["effective_weight_buffer"] or x["parameter_buffer"] or x["weight_buffer"]
        if raw:
            label, buf = raw
        if binding is not None:
            label = projection[binding]+".linear_projection"
        info = (f"{op} {x['backend_op']} run={x['run']} buffer={buf} "
                f"act={x['activation_stream']} result={x['result_stream']} {label}")
        if binding is not None:
            info += f" {binding} bank={banks[binding]}"
        emit(a, a+(count if ii == 1 else 1), f'MXM.{unit}.{op}', info, 1 if ii == 1 else count, ii)
    for x in rows(icu/'vxm_program.csv'):
        a = int(x['accept_cycle'])
        if x['isa'] != 'NVX2':
            raise ValueError('Expected all-NVX2 image')
        emit(a, a+1, 'VXM.Command', f"pc={x['pc']} "+' + '.join(names[a]))
    for x in rows(icu/'vxm_columns.csv'):
        a, off, n, ii = (int(x[k]) for k in ('accept_cycle','issue_offset','repeat','interval'))
        if ii != 1:
            raise ValueError('Expected II=1')
        op = x['operation']
        if op != 'Bypass':
            labels = names[a]
            if a in shared:
                k, pair = shared[a]
                head = pair[dual_lane(k, int(x["column"]), int(x["first_column"]), len(pair),
                                      replay=a in replay)]
                label = dual_label(k, head)
                if k < 2:
                    prefix, stages = label.rsplit(".", 1)
                    label = prefix+"."+stages.split("+")[int(op in ("Add", "Max"))]
                    if a in replay and x["lhs_source"] == "Stream" and op == "Multiply":
                        label = prefix+".scale replay=1"
                labels = [label]
            elif (len(labels) == 3 and labels[0].endswith('.softmax.q0.prob') and
                    labels[1].endswith('.softmax.q0.scale') and labels[2].endswith('.softmax.q0.max')):
                # The command belongs to both heads, each ALU to one.
                branch = (op, x['output_format'])
                roles = {('Multiply', 'BF16'): 0, ('Multiply', 'FP32'): 1, ('Max', 'FP32'): 2}
                if branch not in roles:
                    raise ValueError('unknown interleaved probability and score column')
                labels = [labels[roles[branch]]]
            emit(a+off, a+off+n, 'VXM.ALU'+x['column'],
                 f"{op} pc={x['pc']} {x['output_format']} "+' + '.join(labels))
    for side in 'EW':
        for x in rows(icu/f'sxm_transpose_{side}.icu.csv'):
            if x['opcode'] == 'SXM_FIFO_TRANSPOSE':
                a = int(x['start_cycle'])
                off = int(re.search(r'output_offset=(\d+)', x['details'])[1])
                emit(a, a+off+320, f'SXM.{side}.Transpose', 'SL0 FIFO '+x['details'])
    for f in sorted(icu.glob('mem_*.icu.csv')):
        side, sl, bank = re.fullmatch(r'mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv', f.name).groups()
        for x in rows(f):
            if x['phase'] != 'execution' or not x['opcode'].startswith('MEM_'):
                continue
            op = 'Read' if 'READ' in x['opcode'] else 'Write'
            a = int(x['start_cycle'])
            n, m, k = [int(x[f'count{i}']) for i in range(3)]
            dx, dy, dz = [int(x[f'cycle_stride{i}']) for i in range(3)]
            args = dict(re.findall(r'(\w+)=([^\s]+)', x['details']))
            if k != 1 or a+(n-1)*dx+(m-1)*dy != int(x['end_cycle']):
                raise ValueError('unsupported MEM macro')
            emit(a, a+1, f'MEM.{side}.S{sl}.B{bank}.{op}',
                 f"{x['opcode']} slice={sl} bank={bank} addr={args['address_base']} "
                 f"stream={args['stream']} pc={args['command_ordinal']}",
                 n, dx, int(args['induction_stride0']), m, dy, int(args['induction_stride1']))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open('w', newline='', encoding='utf8') as out:
        writer = csv.writer(out)
        writer.writerow('start end resource detail pattern inner_count inner_interval inner_stride outer_count outer_interval outer_stride skip_first induction base_delta'.split())
        writer.writerows(sorted(events))
    print(output, len(events), limit)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--page-hold', action='store_true')
    args = parser.parse_args()
    export(args.root, args.output)
