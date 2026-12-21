"""Check the independent W2 tail of the H3 S320 W8 MAX FIFO FFN.

Use the full Kernel with absolute logical inputs. Pass a pre-pairing compiler
to check compatibility of the original two independent K reductions as well.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess


MARKER = "ftlpu.plan.independent_activation_sides"
PAIRED = "ftlpu.plan.paired_remainder_rows"
ALTERNATE = "ftlpu.plan.alternate_sum_pages"


def runs(line, elements, count=320):
    assert f'elements = {elements} : i64, kind = "element_runs"' in line
    values = re.search(r"runs = array<i64: ([\d, ]+)>", line)
    numbers = list(map(int, values[1].split(",")))
    assert len(numbers) == count * 4
    return [tuple(numbers[i:i + 4]) for i in range(0, len(numbers), 4)]


def check(plan):
    assert plan.count(MARKER) == 1
    lines = plan.splitlines()
    producers = set()
    for k in (0, 1920):
        name = f"ffn.w2.kpage0.columns5120.kpage{k}.page0"
        inputs = [line for line in lines if f'consumer = "{name}", input = 0 ' in line]
        assert len(inputs) == 12
        blocks = set()
        for line in inputs:
            assert 'kind = "direct_read"' in line and 'contract = "read_projection_words"' in line
            assert "tensor<160x640xbf16>" in line
            producers.add(re.search(r'handoff"\((%\d+)\)', line)[1])
            rows = runs(line, 320 * 3840)
            col = rows[0][0]
            blocks.add(col)
            for r, record in enumerate(rows):
                source = (r % 160) * 640 + (r // 160) * 320
                assert record == (r * 3840 + col, source, 320, 1)
            if k == 0 and col == 1920:
                west = line
        assert blocks == set(range(0, 3840, 320))
    assert len(producers) == 24
    sums = [line for line in lines if 'consumer = "ffn.w2.kpage3840.sum5120"' in line]
    assert len(sums) == 2 and len({re.search(r'handoff"\((%\d+)\)', x)[1] for x in sums}) == 1
    for i in range(2):
        line, = [x for x in sums if f"input = {i} :" in x]
        assert "tensor<320x640xf32>" in line
        for r, record in enumerate(runs(line, 320 * 320)):
            source_row = r // 2 + (r % 2) * 160
            assert record == (r * 320, source_row * 640 + i * 320, 320, 1)
    assert plan.count(PAIRED) == plan.count(ALTERNATE) == 1
    view, = set(re.findall(r"/swap_pairs@\d+:3840,5376,5120,320", plan))
    assert plan.count(view) == 10
    for col in range(0, 5120, 640):
        name = f"ffn.w2.kpage7680.sum{col}"
        rhs, = [line for line in lines if f'consumer = "{name}", input = 1' in line]
        assert 'contract = "read_local_sum_rhs"' in rhs
        assert "tensor<320x1280xf32>" in rhs
        for i, record in enumerate(runs(rhs, 320 * 640, 640)):
            row, word = divmod(i, 2)
            src = row * 1280 + col % 1280 + (1 - word) * 320
            assert record == (i * 320, src, 320, 1)
        if not col:
            first = rhs
    for col in range(0, 5120, 640):
        for name in (f"ffn.w2.kpage7680.sum{col}", f"ffn.w2.kpage11520.sum{col}.fp32"):
            record = tile_record(plan, name)
            assert "previous_row_chain_input = 0 : i64" in record
    return west, first, view


def tile_record(plan, name):
    header = plan.split("\n", 1)[0]
    marker = f'tile = "{name}"'
    assert header.count(marker) == 1
    offset = header.index(marker)
    return header[header.rindex("{drain =", 0, offset):header.index("}", offset) + 1]


def check_sums(root, graph):
    # W2 has four independent FP32 reductions. Finish the weight pages
    # first, then sum each column band in K order and round exactly once.
    nodes = graph["nodes"]
    names = []
    for col in range(0, 5376, 640):
        names.extend([f"ffn.w2.kpage3840.sum{col}", f"ffn.w2.kpage7680.sum{col}",
                      f"ffn.w2.kpage11520.sum{col}.fp32", f"ffn.w2.kpage11520.sum{col}"])
    tail = nodes[-len(names):]
    assert [node["name"] for node in tail] == names
    assert max(w["consumer_node"] for w in graph["weight_page_placements"]) < tail[0]["node"]
    assert graph["native_output_archive_copies"] == 0
    ops = []
    results = []
    with (root / "decoder_layer.schedule.mlir").open(encoding="utf-8") as f:
        for line in f:
            if "ftlpu.schedule.mem_transfer " in line:
                cycle = int(re.search(r"cycle = (\d+)", line)[1])
                if cycle >= tail[0]["nominal_start"]:
                    op = {k: int(v) for k, v in re.findall(r"(\w+) = (-?\d+) : i64", line)}
                    assert op["wave_count"] == op["group_count"] == 1
                    ops.append((cycle, 'opcode = "read"' in line, op))
            elif 'role = "result"' in line and "output_pieces = [" in line:
                results.append(line)
    ops.sort(key=lambda item: item[0])
    writes = {}
    reads = set()
    for cycle, read, op in ops:
        queue = op["hemisphere"], op["slice"], op["bank"]
        owner = next((i for i, n in enumerate(tail)
                      if n["nominal_start"] <= cycle < n["nominal_end"]), None)
        # The 256-column remainder has its own gather. For the full
        # bands each retained left plane must come from the prior sum.
        direct = (owner is not None and owner < len(tail) - 4 and owner % 4 in (1, 2)
                  and op["repeat_interval"] == 6 and op["packed_stream"] % 4 < 2)
        for j in range(op["repeat_count"]):
            key = (*queue, op["address"] + j * op["address_stride"])
            issue = cycle + j * op["repeat_interval"]
            if not read:
                writes[key] = owner, issue, op["repeat_interval"]
            elif direct:
                previous, ready, interval = writes[key]
                assert previous == owner - 1 and interval == 6 and ready < issue
                assert (owner, key) not in reads
                reads.add((owner, key))
    assert Counter(i for i, _ in reads) == Counter({i: 320 * 2 * 4 for i in range(32) if i % 4 in (1, 2)})

    # The last band folds logical rows 160..319 onto the west word.
    result, = results
    text = result.split("output_pieces = [", 1)[1].split("}], slices =", 1)[0] + "}"
    pieces = re.findall(r"\{[^{}]*\}", text)
    assert ", ".join(pieces) == text and len(pieces) == 320 * 17
    seen = set()
    allocations = {a["name"]: a for a in graph["memory_resource_allocations"]}
    retained = set()
    segments = graph["final_output_sources"][0]["segments"]
    assert len(segments) == 320 * 9
    for i, piece in enumerate(pieces):
        row, word = divmod(i, 17)
        band, side = divmod(word, 2)
        if word == 16:
            side = row // 160
        producer = 4 * band + 3
        home, = tail[producer]["direct_output_layouts"]
        node = tail[producer]["node"]
        segment = segments[row * 9 + band]
        assert segment["logical_offset"] == row * 5376 + band * 640
        assert segment["producer_node"] == node and segment["source_stride"] == 1
        if word < 16:
            head, offset = divmod(row, 80)
            assert segment["physical_row_offset"] == offset and segment["west_column"] == 1
            assert segment["physical_column_stride"] == (0 if head else 320)
            assert segment["elements"] == 640 and segment["source_offset"] == 640 * row
            if head:
                name = f"graph.{node}:{-500 - (2 * head - 1)}"
                alloc = allocations[name]
                assert alloc["live_start"] == node and alloc["live_end_exclusive"] == len(nodes) + 1
                assert alloc["side"] == "both" and alloc["rows"] == 80 and alloc["banks"] == [home["bank"]]
                assert [(a["begin"], a["end_exclusive"]) for a in alloc["queue_accesses"]] == [
                    (node, node + 1), (len(nodes), len(nodes) + 1)]
                home = segment["layout"]
                assert home["slices"] == alloc["slices"] and home["base_row"] == alloc["base_row"]
                assert home["bank"] == alloc["banks"][0]
                retained.add(name)
            address = home["base_row"] + offset + (0 if head else 320 * side)
        else:
            assert "physical_column_stride" not in segment and segment["elements"] == 256
            assert segment["source_offset"] == row % 160 * 640 + side * 320
            address = home["base_row"] + row
        fields = dict(re.findall(r"(\w+) = (\d+) : i64", piece))
        assert fields["instruction_count"] == fields["address_stride"] == "1"
        assert int(fields["base_row"]) == address and int(fields["bank"]) == home["bank"]
        assert f'slices = {home["slices"]}' in piece and 'kind = "fp16_pair_planar"' in piece
        fabric = "west" if side else "east"
        assert f'hemisphere = "{fabric}"' in piece
        assert f'storage_shape = [1, {256 if word == 16 else 320}]' in piece
        for plane in home["slices"]:
            key = side, plane, home["bank"], address
            assert key not in seen and writes[key][0] == producer
            if word < 16:
                assert writes[key][2] == 6
            seen.add(key)
    assert len(seen) == 10880 and len(retained) == 24


def check_staged_products(graph, frames, ops):
    """Trace each product quarter from an alternating BF16 pair into the multiplier."""
    nodes = graph["nodes"]
    transfers = graph["linker_mem_transports"]
    homes = {a["name"]: a for a in graph["memory_resource_allocations"]}
    directions = Counter()
    staged = 0
    for i, node in enumerate(nodes):
        if not node["name"].startswith("ffn.product.") or not node["name"].endswith(".fp32"):
            continue
        tap, = [t for t in transfers if t["phase"] == node["name"] and t["local_tap"]]
        peer = [t for t in transfers if t["phase"] == nodes[i - 1]["name"]]
        begin, end = node["nominal_start"], node["nominal_end"]
        launch, = [t for t in frames if begin <= t < end]
        region = [m for m in ops if tap["start"] <= m["cycle"] < end]
        # The first product has no concurrent copy of the preceding result.
        # Its three local copies must still supply both byte planes.
        if not peer:
            staged += 1
            copies = [m for m in region if begin <= m["cycle"] < launch]
            assert len(copies) == 24 and not any(m["tap"] for m in copies)
            assert all(m["repeat_count"] == 40 and m["repeat_interval"] == 1 for m in copies)
            continue
        assert len(peer) == 2 and peer[0]["start"] == tap["start"]
        assert peer[0]["end"] == peer[1]["start"] and tap["vectors"] == 320
        assert launch == begin == peer[1]["end"] and launch >= tap["end"] - 19 + 40
        assert len([m for m in region if m["cycle"] < launch]) == 8 + 6 + 12
        main = [m for m in region if m["group_count"] == 160]
        samples = [m for m in region if m["tap"] and m["repeat_count"] == 40]
        assert len(main) == 6 and len(samples) == 12
        assert all((m["repeat_count"], m["repeat_interval"], m["address_stride"],
                    m["group_interval"], m["group_address_stride"], m["wave_count"])
                   == (2, 1, 160, 2, 1, 1) for m in main)
        source = int(tap["source_side"] == "west")
        directions[source] += 1
        for plane in range(2):
            read, = [m for m in main if m["read"] and m["packed_stream"] == 54 + plane]
            assert read["hemisphere"] == source and read["cycle"] == tap["start"]
            assert read["bank"] == tap["source_bank"] and read["address"] == tap["source_row"]
            assert read["slice"] == tap["source_slice"] + plane
            group = read["slice"] // 4
            for side in range(2):
                local = side == source
                stream = (54 if local else 22) + plane
                home, = [m for m in main if not m["read"] and m["packed_stream"] == stream]
                assert home["hemisphere"] == side and home["tap"] == local
                assert home["slice"] == tap["destination_slice"] + plane
                assert home["bank"] == tap["destination_bank"]
                assert home["address"] == tap["destination_row"]

                def arrival(op):
                    dest = op["slice"] // 4
                    return read["cycle"] + (group - dest if local else group + dest + 2)

                assert group > home["slice"] // 4 and home["cycle"] == arrival(home)
                for head in range(4):
                    port = 34 + 16 * side + 4 * head + plane
                    operand, = [m for m in region if m["read"] and m["packed_stream"] == port
                                and m["cycle"] >= launch]
                    assert operand["cycle"] + 1 + operand["slice"] // 4 == launch + 36
                    assert operand["repeat_interval"] == 6 and operand["repeat_count"] == 40
                    assert operand["address_stride"] == 1
                    if not head:
                        assert operand["slice"] == home["slice"] and operand["bank"] == home["bank"]
                        assert operand["address"] == home["address"] + 160 * side
                        continue
                    aux = homes[f"graph.{i}:{-501 - 3 * (head - 1)}"]
                    assert aux["side"] == "both" and aux["rows"] == 40
                    assert aux["slices"][plane] == operand["slice"] and aux["banks"] == [operand["bank"]]
                    assert aux["base_row"] == operand["address"]
                    same = [m for m in region if m["hemisphere"] == side and
                            m["slice"] == operand["slice"]]
                    sample, consumer = sorted(same, key=lambda m: m["cycle"])
                    assert sample in samples and consumer == operand
                    assert sample["packed_stream"] == stream and sample["slice"] // 4 < home["slice"] // 4
                    assert sample["bank"] == operand["bank"] and sample["address"] == operand["address"]
                    assert sample["wave_count"] == sample["group_count"] == sample["address_stride"] == 1
                    assert sample["repeat_interval"] == 2
                    # Even beats carry the first column, odd beats the second.
                    assert sample["cycle"] == arrival(sample) + 2 * head * 40 + side
                    ready = sample["cycle"] + 39 * 2 + 1 + 19
                    assert ready <= tap["end"] and ready + 12 <= operand["cycle"]
    assert staged == 1 and directions == {0: 22, 1: 22}


def check_retained_captures(graph, ops, frames, timelines, launches, stops):
    """Follow a captured word into the current and next aligned projections."""
    nodes = graph["nodes"]
    queues = {}
    for op in ops:
        queues.setdefault((op["hemisphere"], op["slice"], op["bank"]), []).append(op)
    for queue in queues.values():
        queue.sort(key=lambda m: m["cycle"])

    early, aligned, words = Counter(), 0, 0
    for home in graph["memory_resource_allocations"]:
        if not home["name"].endswith(":-630"):
            continue
        i = int(home["name"].split(".")[1].split(":")[0])
        assert home["side"] == "east" and home["rows"] == 320
        assert len(home["slices"]) == 2 and len(home["banks"]) == 1
        assert home["live_start"] < i and home["live_end_exclusive"] > i + 2
        assert nodes[i]["direct_fifo_capture"] and nodes[i]["source_runs"] == 1
        begin, end = timelines[nodes[i]["name"]]
        words += 1
        # Adjacent captures can overlap. Resolve the launch from its input flight.
        reads = sorted((op for op in ops if op["cycle"] == begin + 1 and op["read"]
                        and op["repeat_count"] == 320), key=lambda op: op["packed_stream"])
        assert len(reads) == 2
        sample = reads[0]["cycle"] + 12 - reads[0]["slice"] // 4
        move, = [s for s in launches if s[0] == sample]
        cycle, side, src, dst = move
        assert side == int(nodes[i]["capture_hemisphere"] == "west")
        for plane, op in enumerate(reads):
            assert op["cycle"] + 12 - op["slice"] // 4 == cycle
            assert op["hemisphere"] == side and op["packed_stream"] == src + plane
        hidden = begin < nodes[i - 1]["nominal_start"]
        if hidden:
            early[side] += 1
            assert (src, dst) == (18, 54)
            donor, = [t for t, span in frames.items() if t <= begin < t + span]
            assert donor + 40 <= begin and end <= donor + frames[donor]
            assert not any(donor <= stop < nodes[i - 1]["nominal_end"] for stop in stops)
        following = timelines[nodes[i + 1]["name"]]
        if following[0] < nodes[i - 1]["nominal_end"]:
            assert following[0] >= nodes[i - 1]["nominal_start"] + 40
            aligned += 1
        carry = timelines[nodes[home["live_end_exclusive"] - 1]["name"]]
        for plane, sl in enumerate(home["slices"]):
            # FIFO latency is 321. A West result also crosses the passive bridge.
            travel = 14 + sl // 4 if side else 12 - sl // 4
            start = cycle + 321 + travel
            queue = queues[0, sl, home["banks"][0]]
            j, = [k for k, op in enumerate(queue) if op["cycle"] == start]
            store, low, high = queue[j:j + 3]
            assert not store["read"] and low["read"] and high["read"]
            assert store["packed_stream"] == (dst % 32 if side else dst) + plane
            if hidden:
                assert start + 320 + 19 + 40 == end
            assert low["cycle"] >= start + 320 + 19 + 12
            for op, offset, count in ((store, 0, 320), (low, 0, 256), (high, 256, 64)):
                assert op["address"] == home["base_row"] + offset
                assert op["repeat_count"] == count
                assert op["address_stride"] == op["repeat_interval"] == 1
                assert op["group_count"] == op["wave_count"] == 1
            for op, interval, beat in ((low, following, 64), (high, carry, 0)):
                assert interval[0] <= op["cycle"] < interval[1]
                sample = op["cycle"] + 12 - sl // 4
                assert any(t + beat == sample and h == 0 and port + plane == op["packed_stream"]
                           for t, h, port, _ in launches)
    assert words == 17 and early == {0: 8, 1: 8} and aligned == 14


def check_projection_bands(graph, ops, frames, compute):
    """Follow both operands of the first page sum and each later projection."""
    nodes = graph["nodes"]
    homes = {a["name"]: a for a in graph["memory_resource_allocations"]}
    split = [a for a in homes if a.endswith(":-760")]
    assert len(split) == 16
    transfers = []
    consumers = set()
    for name in split:
        tile = int(name.split(".")[1].split(":")[0])
        node = nodes[tile]
        match = re.fullmatch(r"ffn\.w2\.kpage(\d+)\.columns(\d+)\.kpage1920\.page0", node["name"])
        assert match
        k, column = map(int, match.groups())
        assert k in (0, 3840, 7680, 11520) and column in range(0, 5120, 1280)
        port = int(k != 0)
        lo, hi = node["nominal_start"], node["nominal_end"]
        bands = [homes[f"graph.{tile}:{slot}"] for slot in (0, -760, -761, -762)]
        assert all(h["rows"] == 160 and h["live_start"] == tile for h in bands[1:])
        end = bands[0]["live_end_exclusive"]
        assert all(h["live_end_exclusive"] == end for h in bands)
        writes = [o for o in ops if lo <= o["cycle"] < hi and not o["read"]]
        assert len(writes) == 64 and all(not o["tap"] for o in writes)
        # Each column pair drains the final 320-row Compute on both sides.
        starts = sorted({a for a, b in compute if lo <= a < hi and b - a == 320})
        assert len(starts) >= 2 and starts[-1] - starts[-2] == 320
        for pair, start in enumerate(starts[-2:]):
            # Two consecutive column bands each have four final arithmetic nodes.
            user = nodes[end - 1 - (1 - pair) * 4]
            suffix = ".fp32" if k == 11520 else ""
            assert user["name"] == f"ffn.w2.kpage{max(k, 3840)}.sum{column + pair * 640}{suffix}"
            consumers.add((user["name"], port))
            first, last = user["nominal_start"], user["nominal_end"]
            assert first in frames
            transfer = [o for o in ops if first <= o["cycle"] < last]
            assert all(o["repeat_interval"] == 6 for o in transfer)
            reads = [o for o in transfer if o["read"] and o["packed_stream"] % 4 // 2 == port]
            assert len(reads) == 32
            for h, home in enumerate(bands):
                base = home["base_row"] + pair * (80 if h else 320)
                for byte, plane in enumerate(home["slices"]):
                    for side in range(2):
                        def matches(o):
                            return (o["hemisphere"] == side and o["slice"] == plane
                                    and o["bank"] == home["banks"][0] and o["address"] == base)

                        write, = filter(matches, writes)
                        read, = filter(matches, reads)
                        assert write["packed_stream"] == 44 + byte and write["repeat_interval"] == 1
                        assert read["packed_stream"] == 32 + 2 * port + side * 16 + h * 4 + byte % 2
                        assert write["repeat_count"] == read["repeat_count"] == 80
                        assert write["address_stride"] == read["address_stride"] == 1
                        # MAX FIFO route delays depend on the physical four-slice group.
                        assert write["cycle"] + plane // 4 == start + 106 + h * 80
                        assert read["cycle"] + plane // 4 == first + 35 + byte // 2
                        assert write["cycle"] + 80 + 19 + 12 <= read["cycle"]
                        transfers.append((write, read, start, pair, h, first))
    assert len(consumers) == 32
    assert len({name for name, _ in consumers}) == 24
    return transfers


def check_captures(root):
    graph = json.loads((root / "graph_plan.json").read_bytes())
    check_sums(root, graph)
    ops, frames, timelines, launches = [], {}, {}, []
    regions = [r for r in graph["physical_schedule"]["regions"]
               if r.get("role", "").endswith("_inside_accumulation")]
    counts = {"opening_inside_accumulation": 3, "panels_inside_accumulation": 2,
              "padding_inside_accumulation": 1}
    assert Counter(r["role"] for r in regions) == {
        "opening_inside_accumulation": 1,
        "panels_inside_accumulation": 21,
        "padding_inside_accumulation": 1,
    }
    stops, captures, compute = [], [], []
    with (root / "decoder_layer.schedule.mlir").open(encoding="utf-8") as f:
        for line in f:
            if "c2c.window.binding:" in line:
                stops.append(int(re.search(r"end = (\d+)", line)[1]))
            elif "ftlpu.schedule.timeline " in line:
                name = re.search(r'name = "([^"]+)"', line)
                if name:
                    fields = dict(re.findall(r"(\w+) = (\d+) :", line))
                    timelines[name[1]] = int(fields["start"]), int(fields["end"])
            elif "ftlpu.schedule.mem_transfer " in line:
                op = {k: int(v) for k, v in re.findall(r"(\w+) = (-?\d+) : i64", line)}
                op["read"] = 'opcode = "read"' in line
                op["tap"] = 'opcode = "write_tap"' in line
                ops.append(op)
            elif "ftlpu.schedule.native_vxm_frames " in line:
                fields = dict(re.findall(r"(\w+) = (\d+) :", line))
                frames[int(fields["cycle"])] = int(fields["frame_interval"])
            elif "ftlpu.schedule.sxm " in line:
                streams = re.search(r"source_streams = \[(\d+), (\d+)\]", line)
                fields = dict(re.findall(r"(\w+) = (\d+) :", line))
                dest = re.search(r"destination_streams = \[(\d+), (\d+)\]", line)
                assert int(streams[2]) == int(streams[1]) + 1 and int(dest[2]) == int(dest[1]) + 1
                launches.append((int(fields["cycle"]), int(fields["hemisphere"]),
                                 int(streams[1]), int(dest[1])))
                if int(streams[1]) in (8, 10):
                    assert int(streams[2]) == int(streams[1]) + 1
                    assert "destination_streams = [36, 37]" in line
                    captures.append(int(re.search(r"cycle = (\d+)", line)[1]))
            elif "ftlpu.schedule.native_w8_tile " in line:
                fields = dict(re.findall(r"(\w+) = (\d+) :", line))
                start = int(fields["cycle"]) + int(fields["compute_offset"])
                compute.append((start, start + int(fields["tokens"])))
    assert len(launches) == 93 and len(frames) == 531
    check_projection_bands(graph, ops, frames, compute)
    check_staged_products(graph, frames, ops)
    check_retained_captures(graph, ops, frames, timelines, launches, stops)
    assert len(stops) == 107 and len(captures) == 46
    for r in regions:
        begin, end = r["start"], r["end"]
        assert r["advanced_by"] > 0 and begin < end
        assert not any(begin <= s < end for s in stops)
        assert sum(begin <= t < end for t in captures) == counts[r["role"]]
        assert any(lo < end and begin < hi for lo, hi in compute)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compile", "kernel", "target-config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--legacy-compile", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    kernel, changed = re.subn(r'ftlpu.artifact_directory = "[^"]+"',
                              f'ftlpu.artifact_directory = "{out.as_posix()}"',
                              args.kernel.read_text(encoding="utf-8"))
    assert changed == 1
    (out / "kernel.mlir").write_bytes(kernel.encode())
    common = ["--input-stage", "kernel", "--input", "kernel.mlir",
              "--target-config", str(args.target_config.resolve()),
              "--icu-compression", "raw-macro", "--sxm-architecture", "fifo",
              "--mxm-execution", "ws", "--require-resolved-handoffs"]

    def run(compiler, flags, label, reject=None):
        result = subprocess.run([str(compiler.resolve()), *common, *flags], cwd=out,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out / (label + ".log")).write_bytes(result.stdout)
        if reject:
            assert result.returncode == 1 and reject.encode() in result.stdout, label
            for f in ("tasks.json", "model.ftlpum", "task0.ftlpu"):
                assert not (out / f).exists(), label
        else:
            result.check_returncode()

    def generate(compiler, label):
        run(compiler, ["--emit-plan", "--output", label + ".mlir"], label)
        return (out / (label + ".mlir")).read_text(encoding="utf-8")

    def replay(label, diagnostic=None):
        run(args.compile, ["--input-plan", label + ".mlir", "--emit-device-tasks",
                           "--verify-icu-issues", "--device-task-inputs", "inputs.txt",
                           "--output", "tasks.json"], label + "-replay", diagnostic)

    plan = generate(args.compile, "current")
    west, first, view = check(plan)
    reversed_words = first.replace("0, 320, 320, 1, 320, 0, 320, 1,",
                                   "0, 0, 320, 1, 320, 320, 320, 1,", 1)
    staged = west.replace('kind = "direct_read"', 'kind = "copy"').replace(
        "read_projection_words", "gather_projection_activation_words")
    shifted = west.replace("1920, 0, 320, 1,", "1920, 1, 320, 1,", 1)
    name = "ffn.w2.kpage7680.sum0"
    record = tile_record(plan, name)
    key = "previous_row_chain_input = "
    wrong_port = record.replace(key + "0 : i64", key + "1 : i64")
    signed = record.replace(key + "0 : i64", key + "0 : si64")
    wide = record.replace(key + "0 : i64", key + "18446744073709551616 : i128")
    tail = "ffn.w2.kpage11520.sum5120.fp32"
    narrow = tile_record(plan, tail)
    forced = narrow.replace("projections =", key + "0 : i64, projections =")
    for label, bad, diagnostic in (
        ("wrong-port", plan.replace(record, wrong_port), "invalid saved overlap constraints at " + name),
        ("signed-port", plan.replace(record, signed), "invalid saved page sum operand at " + name),
        ("wide-port", plan.replace(record, wide), "invalid saved page sum operand at " + name),
        ("narrow-band", plan.replace(narrow, forced), "invalid saved overlap constraints at " + tail),
        ("mistyped", plan.replace(MARKER, MARKER + " = true"), "invalid split activation selection"),
        ("staged", plan.replace(west, staged), "split activation requires a direct projection word per source"),
        ("bad-rows", plan.replace(PAIRED, PAIRED + " = true"), "invalid paired row selection"),
        ("bad-alternate", plan.replace(ALTERNATE, ALTERNATE + " = true"),
         "invalid alternate sum page selection"),
        ("stale-weights", plan.replace(view, view.replace("5120", "4480"), 1),
         "Plan external region disagrees with its input tensor"),
        ("bad-order", plan.replace(first, reversed_words), "Plan changes relative elements"),
        ("wrong-west", plan.replace(west, shifted), "Plan changes relative elements"),
    ):
        assert bad != plan
        (out / (label + ".mlir")).write_bytes(bad.encode())
        replay(label, diagnostic)
    if args.legacy_compile:
        legacy = generate(args.legacy_compile, "legacy")
        assert MARKER not in legacy
        replay("legacy")
    else:
        replay("current")
        check_captures(out)


if __name__ == "__main__":
    main()
