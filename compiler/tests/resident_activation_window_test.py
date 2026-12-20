"""Check MAX FIFO W8 activation-window scheduling and strict saved Plan replay."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile


def make_case(root):
    # Three full/partial column bands. The gate starts 256 lanes into
    # a physical word. This exercises a short final band and two K pages.
    tokens, width, hidden = 320, 3520, 1536
    files = [root / f for f in ('x.bf16', 'up_gate.i8', 'down.i8')]
    files[0].write_bytes(b'\x80\x3f' * (tokens * width))
    files[1].write_bytes(b'\x01' * (width * 2 * hidden))
    files[2].write_bytes(b'\x02' * (hidden * width))
    paths = json.dumps([p.as_posix() for p in files])
    up = ', '.join(['0.125'] * (11 * 10))
    down = ', '.join(['0.0625'] * (5 * 11))
    text = """module attributes {ftlpu.projection_consumer_overlap = true} {
  func.func @decoder_layer(%arg0: tensor<320x3520xbf16>, %arg1: tensor<3520x3072xi8>, %arg2: tensor<1536x3520xi8>) -> tensor<320x3520xbf16> attributes {ftlpu.artifact_directory = "@ROOT@", ftlpu.logical_inputs = @FILES@} {
    %0 = "ftlpu.kernel.matmul"(%arg0, %arg1) <{k = 3520 : i64, m = 320 : i64, n = 3072 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> {ftlpu.logical_name = "ffn.w1", ftlpu.logical_region = 0 : i64, rhs_block_scales = array<f32: @UP@>} : (tensor<320x3520xbf16>, tensor<3520x3072xi8>) -> tensor<320x3072xf32>
    %1 = ftlpu.kernel.vector_alu %0, %0 {ftlpu.logical_name = "ffn.w1.bf16", ftlpu.logical_region = 1 : i64, immediate = 0.000000e+00 : f32, kind = "cast", reduce = false, use_immediate = true} : (tensor<320x3072xf32>, tensor<320x3072xf32>) -> tensor<320x3072xbf16>
    %2 = ftlpu.kernel.reshape %1 {ftlpu.logical_name = "ffn.split_channels", ftlpu.logical_region = 2 : i64} : (tensor<320x3072xbf16>) -> tensor<320x2x1536xbf16>
    %3 = ftlpu.kernel.transpose %2 {ftlpu.logical_name = "ffn.split_order", ftlpu.logical_region = 3 : i64, permutation = array<i64: 1, 0, 2>} : (tensor<320x2x1536xbf16>) -> tensor<2x320x1536xbf16>
    %4 = ftlpu.kernel.reshape %3 {ftlpu.logical_name = "ffn.two_inputs", ftlpu.logical_region = 4 : i64} : (tensor<2x320x1536xbf16>) -> tensor<2x491520xbf16>
    %5 = "ftlpu.kernel.slice_rows"(%4) <{offset = 0 : i64}> {ftlpu.logical_name = "ffn.up.slice", ftlpu.logical_region = 5 : i64} : (tensor<2x491520xbf16>) -> tensor<1x491520xbf16>
    %6 = ftlpu.kernel.reshape %5 {ftlpu.logical_name = "ffn.up", ftlpu.logical_region = 6 : i64} : (tensor<1x491520xbf16>) -> tensor<320x1536xbf16>
    %7 = "ftlpu.kernel.slice_rows"(%4) <{offset = 1 : i64}> {ftlpu.logical_name = "ffn.gate.slice", ftlpu.logical_region = 7 : i64} : (tensor<2x491520xbf16>) -> tensor<1x491520xbf16>
    %8 = ftlpu.kernel.reshape %7 {ftlpu.logical_name = "ffn.gate", ftlpu.logical_region = 8 : i64} : (tensor<1x491520xbf16>) -> tensor<320x1536xbf16>
    %9 = ftlpu.kernel.vector_alu %8, %8 {ftlpu.logical_name = "ffn.silu", ftlpu.logical_region = 9 : i64, immediate = 0.000000e+00 : f32, kind = "silu", reduce = false, use_immediate = true} : (tensor<320x1536xbf16>, tensor<320x1536xbf16>) -> tensor<320x1536xbf16>
    %10 = ftlpu.kernel.vector_alu %9, %6 {ftlpu.logical_name = "ffn.product", ftlpu.logical_region = 10 : i64, ftlpu.vector_require_fp32, immediate = 0.000000e+00 : f32, kind = "multiply", reduce = false, use_immediate = false} : (tensor<320x1536xbf16>, tensor<320x1536xbf16>) -> tensor<320x1536xbf16>
    %11 = "ftlpu.kernel.matmul"(%10, %arg2) <{k = 1536 : i64, m = 320 : i64, n = 3520 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> {ftlpu.logical_name = "ffn.w2", ftlpu.logical_region = 11 : i64, rhs_block_scales = array<f32: @DOWN@>} : (tensor<320x1536xbf16>, tensor<1536x3520xi8>) -> tensor<320x3520xf32>
    %12 = ftlpu.kernel.vector_alu %11, %11 {ftlpu.logical_name = "ffn.w2.bf16", ftlpu.logical_region = 12 : i64, immediate = 0.000000e+00 : f32, kind = "cast", reduce = false, use_immediate = true} : (tensor<320x3520xf32>, tensor<320x3520xf32>) -> tensor<320x3520xbf16>
    return %12 : tensor<320x3520xbf16>
  }
}
"""
    (root / 'kernel.mlir').write_text(
        text.replace('@ROOT@', root.as_posix()).replace('@FILES@', paths)
        .replace('@UP@', up).replace('@DOWN@', down), encoding='utf8')


def check_delayed_inputs(graph, *, assembled_tail=False):
    """Check both consumers of each FP32 tail and the later BF16 product."""
    nodes = {n['name']: n['node'] for n in graph['nodes']}
    homes = {a['name']: a for a in graph['memory_resource_allocations']}
    local_bank = False
    for column in range(0, 1536, 320):
        name = f'ffn.silu.r0.c{column}.'
        tail = nodes[name + 'tail']
        denom = nodes[name + 'denom']
        numerator = nodes[name + 'numerator']
        result = nodes[name + 'result']
        product = nodes[f'ffn.product.r0.c{column}.fp32']
        for writer, readers, planes, port in (
                (tail, [denom, numerator], 4, 1),
                (result, [product], 2, 0)):
            fallback = assembled_tail and column == 0 and writer == tail
            stages = [writer] if fallback else [writer, *readers]
            for slot in (-501, -503, -505):
                home = homes[f'graph.{writer}:{slot}']
                if (home['side'] != 'both' or home['rows'] != 40 or
                        len(home['slices']) != planes or home['live_start'] != writer or
                        home['live_end_exclusive'] != stages[-1] + 1):
                    raise AssertionError((name, stages, home))
                accesses = {i for r in home['queue_accesses']
                            for i in range(r['begin'], r['end_exclusive'])}
                if accesses != set(stages):
                    raise AssertionError((name, stages, accesses))
                if writer == result and home['banks'] == [0]:
                    local_bank = True
            # Each secondary head of the binary reader has three ports.
            # A retained input replaces just the corresponding staging slot.
            for head in range(3):
                key = f'graph.{readers[-1]}:{-500 - 3 * head - port}'
                if (key in homes) != fallback:
                    raise AssertionError((name, key, fallback))
    if not local_bank:
        raise AssertionError('no delayed BF16 column on the alternate bank')


def check_inverse_halves(graph, *, first_assembled=False):
    """The upper half survives the numerator but never occupies its read ports."""
    nodes = {n['name']: n['node'] for n in graph['nodes']}
    homes = {a['name']: a for a in graph['memory_resource_allocations']}
    for column in range(0, 1536, 320):
        prefix = f'ffn.silu.r0.c{column}.'
        writer = nodes[prefix + 'inverse']
        reader = nodes[prefix + 'result.fp32']
        high = homes[f'graph.{writer}:-502']
        assembled = first_assembled and column == 0
        access = {n for span in high['queue_accesses']
                  for n in range(span['begin'], span['end_exclusive'])}
        if (reader != writer + 2 or nodes[prefix + 'numerator'] != writer + 1 or
                high['rows'] != 80 or high['side'] != 'both' or len(high['slices']) != 4 or
                high['live_start'] != writer or
                high['live_end_exclusive'] != (writer if assembled else reader) + 1 or
                access != ({writer} if assembled else {writer, reader})):
            raise AssertionError((prefix, high, access))
        # Heads 1 and 3 each need a 40-row copy. Head 2 reads the saved
        # upper half directly only when the numerator is also retained.
        for slot in (-501, -504, -507):
            key = f'graph.{reader}:{slot}'
            if (key in homes) != (assembled or slot != -504):
                raise AssertionError((prefix, key, assembled))


def check_concurrent_capture(graph, schedule):
    """Verify that an early FIFO input has a separate read path from the cast."""
    timeline, transfers, captures = {}, [], []
    for line in schedule.splitlines():
        fields = {k: int(v) for k, v in re.findall(r'(\w+) = (\d+) :', line)}
        if 'ftlpu.schedule.timeline ' in line and '.open64"' in line:
            timeline[re.search(r'name = "([^"]+)"', line)[1]] = fields
        elif 'ftlpu.schedule.mem_transfer ' in line:
            fields['read'] = 'opcode = "read"' in line
            transfers.append(fields)
        elif 'ftlpu.schedule.sxm ' in line and 'source_streams = [18, 19]' in line:
            if 'destination_streams = [36, 37]' not in line or 'opcode = "transpose"' not in line:
                raise AssertionError(line)
            captures.append(fields)

    found = 0
    for prev, node in zip(graph['nodes'], graph['nodes'][1:]):
        if not prev['name'].endswith('.result') or node['name'] not in timeline:
            continue
        start, end = prev['nominal_start'], prev['nominal_end']
        opening = timeline[node['name']]['start']
        if opening >= end:
            continue
        sxm = [s for s in captures if opening <= s['cycle'] < end]
        if len(sxm) != 1:
            raise AssertionError((node['name'], sxm))
        side = sxm[0]['hemisphere']
        active = [m for m in transfers if start <= m['cycle'] < end and m['hemisphere'] == side]
        feeds = [m for m in active if m['packed_stream'] in (18, 19)]
        if (sorted(m['packed_stream'] for m in feeds) != [18, 19] or
                len({m['slice'] for m in feeds}) != 2 or
                any(not m['read'] or not opening <= m['cycle'] < sxm[0]['cycle'] or
                    m['repeat_count'] != 320 or m['repeat_interval'] != 1 or
                    m['address_stride'] != 1 or m['group_count'] != 1 or m['wave_count'] != 1
                    for m in feeds)):
            raise AssertionError((node['name'], feeds))
        occupied = {m['slice'] for m in feeds}
        for m in active:
            if m not in feeds and (m['slice'] in occupied or m['packed_stream'] in (50, 51)):
                raise AssertionError((node['name'], m))
        found += 1
    if not found or found != len(captures):
        raise AssertionError(('unverified concurrent FIFO capture', found, len(captures)))


def check_fifo_product(graph, plan, schedule):
    """The four full products feed both MXM sides. Only the tail feeds one FIFO."""
    for column in range(0, 1536, 320):
        name = f'ffn.product.r0.c{column}'
        copies = [t for t in graph['linker_mem_transports']
                  if t['phase'] == name and t['route'] == 'passive_sr']
        directions = sorted((t['source_side'], t['destination_side']) for t in copies)
        expected = [('west', 'east')]
        if column < 1280:
            expected.insert(0, ('east', 'west'))
        if directions != expected or any(t['vectors'] != 160 or t['byte_planes'] != 2
                                         or t['local_tap'] for t in copies):
            raise AssertionError((name, copies))
    edge, = [line for line in plan.splitlines() if 'ftlpu.plan.handoff' in line
             and 'consumer = "ffn.w2.pad_k0.features"' in line]
    if 'kind = "direct_read"' not in edge or 'contract = "read_fifo_east_words"' not in edge:
        raise AssertionError(edge[:240])
    tail, = copies
    if tail['destination_row'] < 160:
        raise AssertionError(tail)
    # Derive the planar source from the delivered upper half. The first
    # transpose must see both halves on East before it can pad K.
    page = next(n for n in graph['nodes'] if n['name'] == 'ffn.w2.page0')
    reads = []
    for line in schedule.splitlines():
        if 'ftlpu.schedule.mem_transfer ' not in line or 'opcode = "read"' not in line:
            continue
        fields = {k: int(n) for k, n in re.findall(r'(\w+) = (\d+) :', line)}
        if (tail['end'] <= fields['cycle'] < page['nominal_start'] and
                fields['bank'] == tail['destination_bank'] and
                fields['address'] == tail['destination_row'] - 160 and
                fields['slice'] in (tail['destination_slice'], tail['destination_slice'] + 1)):
            reads.append((fields['hemisphere'], fields['slice'], fields['repeat_count'],
                          fields['address_stride'], fields['group_count'], fields['wave_count']))
    if sorted(reads) != [(0, tail['destination_slice'] + p, 320, 1, 1, 1) for p in (0, 1)]:
        raise AssertionError((tail, reads))


def check_retained_unary(graph, schedule):
    """Verify MAX split-row input arrivals and the preceding frame/stream drain."""
    frames, events = {}, []
    for line in schedule.splitlines():
        is_mem = 'ftlpu.schedule.mem_transfer ' in line
        if not is_mem and 'ftlpu.schedule.native_vxm_frames ' not in line:
            continue
        f = {k: int(n) for k, n in re.findall(r'(\w+) = (\d+) :', line)}
        first = f['cycle']
        if is_mem:
            last = first + sum((f[k+'_count'] - 1) * f[k+'_interval']
                               for k in ('repeat', 'group', 'wave'))
            events.append((first, last + 1, 'opcode = "read"' in line, f))
        else:
            frames[first] = first + f['frame_interval']
    paired = {r['node'] + 4 for r in graph['physical_schedule']['regions']
              if r.get('role') == 'anchored_weight_page'}
    checked = 0
    for node in graph['nodes']:
        name = node['name']
        if not (name.endswith(('.denom', '.result')) or
                re.fullmatch(r'ffn\.product\.r0\.c[0-9]+', name)):
            continue
        cmd = node['nominal_start']
        end = frames[cmd]
        reads = [m for t, _, read, m in events
                 if cmd <= t < end and read and m['packed_stream'] >= 32]
        # MAX routes each four-byte operand as a pair of two-byte samples.
        arrivals = sorted(m['cycle'] - cmd + m['slice'] // 4 + 1 for m in reads)
        if node['node'] in paired:
            # The fourth frame starts inside an active MXM window. Its
            # input is two segments per port, each from a native tail write.
            if not name.endswith('.denom') or end - cmd != 525:
                raise AssertionError((name, end - cmd))
            tail = graph['nodes'][node['node'] - 1]
            source = [m for t, e, read, m in events if not read and
                      tail['nominal_start'] <= t < tail['nominal_end'] and
                      m['repeat_interval'] == 6]
            if len(source) != len(reads) or len(reads) != 32:
                raise AssertionError((name, len(source), len(reads)))
            def address(m):
                return tuple(m[k] for k in ('hemisphere', 'slice', 'bank', 'address'))
            written = {address(m): m for m in source}
            for m in reads:
                prev = written.pop(address(m))
                side = m['hemisphere']
                stream = prev['packed_stream'] % 8
                phase = 23 + 240 * ((stream // 2) % 2) + (m['slice'] % 4) // 2
                arrival = m['cycle'] - cmd + m['slice'] // 4 + 1
                if (any((x['repeat_count'], x['repeat_interval'], x['address_stride']) !=
                        (40, 6, 1) for x in (prev, m)) or arrival != phase or
                        m['packed_stream'] != 32 + side * 16 + 8 * (stream // 4) + stream % 2 or
                        m['cycle'] - (prev['cycle'] + 39 * 6 + 1) < 19 + 12):
                    raise AssertionError((name, prev, m))
            if written or cmd - max(e for t, e in frames.items() if t < cmd) < 12:
                raise AssertionError((name, cmd))
            checked += 1
            continue
        if arrivals != [23] * 16 + [24] * 16:
            raise AssertionError((name, arrivals))
        first = min(m['cycle'] for m in reads)
        prev = max(e for t, e, _, _ in events if t < cmd)
        gap = cmd - max(e for t, e in frames.items() if t < cmd)
        if first - cmd < 12 or first - prev < 40 or gap < 12:
            raise AssertionError((name, first, prev, cmd, gap))
        checked += 1
    if checked != 15:
        raise AssertionError(('retained unary', checked))


def check_retained_special(graph, schedule):
    """Check split FP32 inputs on MAX, including each 40-row transition."""
    windows = {r['node'] + 2 for r in graph['physical_schedule']['regions']
               if r.get('role') == 'anchored_weight_page'}
    frames, events = {}, []
    for line in schedule.splitlines():
        is_mem = 'ftlpu.schedule.mem_transfer ' in line
        if not is_mem and 'ftlpu.schedule.native_vxm_frames ' not in line:
            continue
        f = {k: int(n) for k, n in re.findall(r'(\w+) = (\d+) :', line)}
        first = f['cycle']
        if is_mem:
            last = first + sum((f[k+'_count'] - 1) * f[k+'_interval']
                               for k in ('repeat', 'group', 'wave'))
            events.append((first, last + 1, 'opcode = "read"' in line, f))
        else:
            frames[first] = first + f['frame_interval']
    counts = [0, 0]
    for node in graph['nodes']:
        name = node['name']
        if not name.endswith(('.exp', '.reciprocal')):
            continue
        cmd = node['nominal_start']
        if cmd not in frames:
            # The staged seed still has a transfer train before the frame.
            continue
        exp = name.endswith('.exp')
        reserved = node['node'] in windows
        lead = 36 if reserved else 23
        observed = {}
        for t, _, read, m in events:
            if not (cmd <= t < frames[cmd] and read and m['packed_stream'] >= 32):
                continue
            if (m['repeat_count'], m['repeat_interval']) != ((40, 10) if exp else (80, 9)):
                raise AssertionError((name, m))
            key = (m['hemisphere'], m['packed_stream'])
            observed.setdefault(key, []).append(t - cmd + m['slice'] // 4 + 1)
        if len(observed) != 8:
            raise AssertionError((name, observed))
        for (side, port), arrivals in observed.items():
            low = lead + 2 * ((port % 16) // 8) + side
            expected = [low, low + 1]
            if exp:
                expected.extend((low + 400, low + 401))
            if sorted(arrivals) != expected:
                raise AssertionError((name, port, arrivals, expected))
        if not reserved:
            counts[int(exp)] += 1
            first = min(t for t, _, read, m in events
                        if cmd <= t < frames[cmd] and read and m['packed_stream'] >= 32)
            prev = max(e for t, e, _, _ in events if t < cmd)
            gap = cmd - max(e for t, e in frames.items() if t < cmd)
            if first - cmd < 12 or first - prev < 40 or gap < 12:
                raise AssertionError((name, first, prev, cmd, gap))
    if counts != [5, 3]:
        raise AssertionError(('split special', counts))


def check(args, root):
    make_case(root)
    base = [args.compile.resolve(), '--input-stage', 'kernel', '--input', 'kernel.mlir',
            '--target-config', args.target_config.resolve(), '--sxm-architecture', 'fifo',
            '--mxm-execution', 'ws', '--icu-compression', 'raw-macro', '--require-resolved-handoffs']
    subprocess.run([*base, '--emit-plan', '--output', 'plan.mlir'], cwd=root, check=True)
    plan = (root / 'plan.mlir').read_text(encoding='utf8')
    replay = [*base, '--emit-device-tasks', '--device-task-inputs', 'inputs.txt',
              '--verify-icu-issues', '--input-plan']
    subprocess.run([*replay, 'plan.mlir', '--output', 'tasks.json'], cwd=root, check=True)
    graph = json.loads((root / 'graph_plan.json').read_bytes())
    check_delayed_inputs(graph)
    check_inverse_halves(graph)
    regions = graph['physical_schedule']['regions']
    anchors = [r for r in regions if r.get('role') == 'anchored_weight_page']
    budgets = [r for r in regions if r.get('role') == 'reverse_sr_budget']
    if len(anchors) != 2 or len(budgets) != 8:
        raise AssertionError((anchors, budgets))
    if any(r['free'] < r['required'] or
           len(set(r['earlier']) | set(r['member'])) != r['required'] for r in budgets):
        raise AssertionError(budgets)
    # Check the compiled frame interval only. Actual arithmetic overlap
    # must be measured from the runtime trace separately.
    schedule = (root / 'decoder_layer.schedule.mlir').read_text(encoding='utf8')
    check_concurrent_capture(graph, schedule)
    check_fifo_product(graph, plan, schedule)
    check_retained_unary(graph, schedule)
    check_retained_special(graph, schedule)
    compute, frames = set(), []
    for line in schedule.splitlines():
        if 'ftlpu.schedule.native_w8_tile ' in line:
            fields = dict(re.findall(r'(\w+) = (\d+) :', line))
            first = int(fields['cycle']) + int(fields['compute_offset'])
            compute.update(range(first, first + int(fields['tokens'])))
        elif 'ftlpu.schedule.native_vxm_frames ' in line:
            fields = dict(re.findall(r'(\w+) = (\d+) :', line))
            first = int(fields['cycle'])
            frames.append(range(first, first + int(fields['frame_interval'])))
    for anchor in anchors:
        index = anchor['node']
        members = [b['node'] for b in budgets if index < b['node'] <= index + 4]
        if sorted(members) != list(range(index + 1, index + 5)):
            raise AssertionError((anchor, members))
        tail = graph['nodes'][index + 3]
        if not tail['name'].endswith('.tail'):
            raise AssertionError(tail['name'])
        matches = [f for f in frames if tail['nominal_start'] <= f.start < tail['nominal_end']]
        page = range(anchor['start'], anchor['end'])
        if len(matches) != 1 or not compute.intersection(page, matches[0]):
            raise AssertionError(('tail frame outside MXM computation', anchor))

        denom = graph['nodes'][index + 4]
        command = denom['nominal_start']
        entry, = [m for m in budgets if m['node'] == index + 4]
        ports = {32, 33, 40, 41, 48, 49, 56, 57}
        frame, = [f for f in frames if f.start == command]
        issue, = [line for line in schedule.splitlines()
                  if 'ftlpu.schedule.native_vxm_frames ' in line and f'cycle = {command} :' in line]
        fields = {k: int(v) for k, v in re.findall(r'(\w+) = (\d+) :', issue)}
        if (fields['global_word'], fields['active_mask'], fields['resident_count'],
                fields['immediate_mask']) != (609, 51, 80, 17):
            raise AssertionError(issue)
        if (set(entry['member']) != ports or entry['required'] != 16 or
                not compute.intersection(page, frame, range(command + 23, command + 503, 6))):
            raise AssertionError(('paired seed outside MXM computation', anchor))

    # Each interior transpose transfers four contiguous panels and a
    # retained suffix. Both edge words keep their original storage.
    panels = 'ftlpu.plan.fifo_panels'
    quarters = 'ftlpu.plan.fifo_quarters'
    if plan.count(panels) != 1 or plan.count(quarters) != 1:
        raise AssertionError('FIFO panel flags')
    for i, column in enumerate(range(0, 1536, 320)):
        producer = f'ffn.silu.r0.c{column}.x.r0.open64'
        buffers = [line for line in plan.splitlines()
                   if 'ftlpu.plan.buffer' in line and f'producer = "{producer}"' in line]
        shapes = [re.search(r'-> tensor<(\d+)x320xbf16>', b) for b in buffers]
        expected = [320] if i in (0, 4) else [64] * 5
        if not all(shapes) or [int(m[1]) for m in shapes] != expected:
            raise AssertionError((producer, buffers))
    # An untyped flag must remain a unit attribute. The finer partition
    # requires the enclosing panel selection on every saved Plan.
    for old, new, diagnostic in (
            (panels + ', ', '', 'invalid FIFO panel partition'),
            (quarters, quarters + ' = true', 'invalid FIFO panel partition'),
            (panels, panels + ' = 1 : i64', 'invalid FIFO panel selection')):
        variant = plan.replace(old, new, 1)
        if variant == plan:
            raise AssertionError(old)
        (root / 'panel-invalid.mlir').write_text(variant, encoding='utf8')
        attempt = subprocess.run([*replay, 'panel-invalid.mlir', '--output', 'panel-invalid.json'],
                                 cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 encoding='utf8', errors='replace')
        if (attempt.returncode != 1 or diagnostic not in attempt.stdout or
                (root / 'panel-invalid.json').exists()):
            raise AssertionError((old, attempt.stdout[-800:]))

    # The tail has two readers. Both must agree on which side holds each column.
    retained = 'previous_row_chain_input = 0 : i64, '
    ungrouped = 'groups = array<i64: -1,'
    parallel = 'groups = array<i64: 0,'

    def change_tile(name, old, new, text=None):
        if text is None:
            text = plan
        pattern = r'\{[^{}]*tile = "ffn\.silu\.r0\.c0\.' + re.escape(name) + r'"[^{}]*\}'
        matches = re.findall(pattern, text)
        if len(matches) != 1 or matches[0].count(old) != 1:
            raise AssertionError((name, old))
        return text.replace(matches[0], matches[0].replace(old, new))

    # Restore all groups before checking either reader. A parallel
    # second reader also invalidates the first reader's saved handoff.
    for name, old, new, rejected in [
            ('result.fp32', ungrouped, parallel, 'result.fp32'),
            ('denom', retained, 'previous_row_chain_input = 1 : i64, ', 'denom'),
            ('denom', ungrouped, parallel, 'denom'),
            ('numerator', ungrouped, parallel, 'denom')]:
        variant = change_tile(name, old, new)
        (root / 'invalid.mlir').write_text(variant, encoding='utf8')
        invalid = subprocess.run([*replay, 'invalid.mlir', '--output', 'invalid.json'],
                                 cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 encoding='utf8', errors='replace')
        expected = 'invalid saved overlap constraints at ffn.silu.r0.c0.' + rejected
        if invalid.returncode != 1 or expected not in invalid.stdout or (root / 'invalid.json').exists():
            raise AssertionError((name, old, invalid.stdout[-800:]))

    # A paired seed must refer to the actual window and both retained inputs.
    key = 'prefer_paired_seed_window'
    saved = f'{key} = {anchors[0]["node"]} : i64, '
    seed = re.search(r'prefer_split_seed_assembly = (\d+) : i64, ', plan)
    if not seed or plan.count(key) != 2 or plan.count(saved) != 1:
        raise AssertionError('paired denominator preferences')
    for variant in (
            change_tile('inverse', saved, f'{key} = false, '),
            change_tile('inverse', saved, saved.replace('i64', 'i32')),
            change_tile('inverse', saved, f'{key} = 0 : i64, '),
            change_tile('inverse', seed[0], ''),
            change_tile('denom', retained, '')):
        (root / 'wrong-seed.mlir').write_text(variant, encoding='utf8')
        bad = subprocess.run([*replay, 'wrong-seed.mlir', '--output', 'wrong-seed.json'],
                             cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             encoding='utf8', errors='replace')
        if (bad.returncode != 1 or (root / 'wrong-seed.json').exists() or
                'invalid saved paired seed window at ffn.silu.r0.c0.inverse' not in bad.stdout):
            raise AssertionError(bad.stdout[-800:])

    # Replay older three-frame Plans independently of the optional fourth frame.
    plan = re.sub(r'prefer_paired_seed_window = \d+ : i64, ', '', plan)
    if key in plan:
        raise AssertionError('unexpected paired seed annotation')
    (root / 'three.mlir').write_text(plan, encoding='utf8')
    subprocess.run([*replay, 'three.mlir', '--output', 'three.json'], cwd=root, check=True)
    legacy = json.loads((root / 'graph_plan.json').read_bytes())
    if sum(r.get('role') == 'reverse_sr_budget' for r in legacy['physical_schedule']['regions']) != 6:
        raise AssertionError('three-member windows were not restored')

    # Replay must still accept the assembled form of each operand.
    seed = re.search(r'prefer_split_seed_assembly = (\d+) : i64, ', plan)
    if not seed:
        raise AssertionError('missing seed preference')
    peer = f'prefer_split_peer_rhs = {seed[1]} : i64, '
    no_seed = change_tile('inverse', seed[0], '')
    no_exchange = change_tile('inverse', peer + seed[0], '')
    assembled = change_tile('denom', retained, '')
    full_rhs = change_tile('result.fp32', retained, '')
    for variant in (no_seed, no_exchange, full_rhs, assembled):
        if variant == plan:
            raise AssertionError('expected an optional row-chain transfer')
        (root / 'compatible.mlir').write_text(variant, encoding='utf8')
        subprocess.run([*replay, 'compatible.mlir', '--output', 'compatible.json'],
                       cwd=root, check=True)
        if variant == full_rhs:
            check_inverse_halves(json.loads((root / 'graph_plan.json').read_bytes()), first_assembled=True)
        if variant == assembled:
            fallback = json.loads((root / 'graph_plan.json').read_bytes())
            check_delayed_inputs(fallback, assembled_tail=True)

    # The quarter assembly reuses the denominator selected by the peer exchange.
    for variant in (change_tile('inverse', peer, ''),
                    change_tile('inverse', seed[0], seed[0].replace(seed[1], str(int(seed[1]) + 1), 1))):
        (root / 'invalid.mlir').write_text(variant, encoding='utf8')
        invalid = subprocess.run([*replay, 'invalid.mlir', '--output', 'invalid.json'],
                                 cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 encoding='utf8', errors='replace')
        expected = 'invalid saved split seed assembly at ffn.silu.r0.c0.inverse'
        if invalid.returncode != 1 or expected not in invalid.stdout or (root / 'invalid.json').exists():
            raise AssertionError(invalid.stdout[-800:])

    # The third frame is optional. Replay a two-member window, but
    # reject a drain within the window and a fourth claimed member.
    tail_group = re.search(
        r'groups = array<i64: -1, -1, -1, -1, -1, -1, (\d+)>[^{}]*'
        r'tile = "ffn\.silu\.r0\.c0\.tail"', plan)
    if not tail_group:
        raise AssertionError('missing third window member')
    slot = f', {tail_group[1]}>'
    outside = ', -1>, opens_window'
    inside = slot + ', opens_window'
    short = change_tile('tail', inside, outside)
    (root / 'short.mlir').write_text(short, encoding='utf8')
    subprocess.run([*replay, 'short.mlir', '--output', 'short.json'], cwd=root, check=True)
    restored = json.loads((root / 'graph_plan.json').read_bytes())
    counts = restored['physical_schedule']['regions']
    if sum(r.get('role') == 'reverse_sr_budget' for r in counts) != 5:
        raise AssertionError('two-member window was not restored')

    # A narrower workspace is legal outside the window. It cannot
    # stand in for four independent chains within the third member.
    quarters = 'row_chain_planes = array<i64: 4, 4, 4, 4, 4, 4>'
    halves = 'row_chain_planes = array<i64: 4, 4>'
    wrong_tail = change_tile('tail', quarters, halves)
    no_tail = change_tile('tail', retained, '', wrong_tail)
    no_denom = change_tile('denom', retained, '', wrong_tail)
    plain = change_tile('denom', retained, '', no_tail)
    for variant in (wrong_tail, no_tail, no_denom, plain):
        (root / 'narrow.mlir').write_text(variant, encoding='utf8')
        rejected = subprocess.run([*replay, 'narrow.mlir', '--output', 'narrow.json'],
                                  cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  encoding='utf8', errors='replace')
        if (rejected.returncode != 1 or (root / 'narrow.json').exists() or
                not any(d in rejected.stdout for d in ('invalid saved overlap constraints',
                                                       'inconsistent split-row projection window'))):
            raise AssertionError(rejected.stdout[-800:])

    # Corrupt one part of the window contract at a time.
    start = plan.index('opens_window = true')
    ports = re.search(r'row_chain_planes = array<i64: [^>]+>, ', plan[start:])[0]
    for old, new in [('opens_window = true', 'opens_window = false'),
                     ('resident_activation_overlap = true', 'resident_activation_overlap = false'),
                     (ports, ''),
                     ('drain = false', 'drain = true'),
                     (outside, inside)]:
        if old == outside:
            changed = change_tile('denom', old, new)
        elif old == 'drain = false':
            changed = change_tile('tail', old, new)
        else:
            changed = plan.replace(old, new, 1)
        if changed == plan:
            raise AssertionError(old)
        (root / 'bad.mlir').write_text(changed, encoding='utf8')
        bad = subprocess.run([*replay, 'bad.mlir', '--output', 'rejected.json'], cwd=root,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf8',
                             errors='replace')
        if bad.returncode != 1 or not any(d in bad.stdout for d in (
                'invalid saved overlap constraints', 'inconsistent split-row projection window')):
            raise AssertionError((old, bad.stdout[-800:]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile', required=True, type=Path)
    parser.add_argument('--target-config', required=True, type=Path)
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args(), Path(tmp).resolve())
