"""Check exported native stores directly against a serialized launch image."""
import csv
import json
import struct
import subprocess
import tempfile
from pathlib import Path


def _check_mxm_runs(raw, unit, runs):
    """Audit the CSV against the linked NMX2 image, including optional run words."""
    streams = ("compute", "load", "parameter", "dequant", "backend")
    # The five parameter stream IDs have no per-run CSV fields.
    layout = struct.Struct("<4s5I20xI")
    if len(raw) < layout.size or len(raw) % 4:
        raise ValueError(f"NMX2 unit {unit}: incomplete image")
    magic, rows, bank, owner, result, weight, count = layout.unpack_from(raw)
    if magic != b"NMX2" or unit != owner or not count or len(runs) < count:
        raise ValueError(f"NMX2 unit {unit}: image and CSV run counts or owner disagree")
    words = (value for value, in struct.iter_unpack("<I", memoryview(raw)[layout.size:]))
    records = iter(runs)
    for index in range(count):
        try:
            header, start = next(words), next(words)
            repeat = next(words) if header & 32 else 1
            interval = next(words) if header & 64 else 1
            step = next(words) if header & 128 else 0
            if step >= 1 << 31:
                step -= 1 << 32
            outer, period, stride, toggle = 1, 0, 0, 0
            if header >> 31:
                ext, period = next(words), next(words)
                outer, toggle = ext & 0x3fffffff, ext >> 31
                if ext & 0x40000000:
                    stride = next(words)
                    if stride >= 1 << 31:
                        stride -= 1 << 32
                if outer < 2 or not period or (toggle and (header & 7) > 1):
                    raise ValueError("invalid NMX2 outer fields")
            expected = dict(unit=unit, run=index, stream=streams[header & 7],
                            count=repeat, interval=interval,
                            address_step=step, per_token=(header >> 3) & 1,
                            task_weight_buffer=(header >> 4) & 1, rows=rows,
                            weight_buffer=bank, result_stream=result, weight_q_stream=weight)
        except (IndexError, StopIteration) as exc:
            raise ValueError(f"NMX2 unit {unit}: invalid run {index}") from exc
        for tile in range(outer):
            run = next(records, None)
            if run is None:
                raise ValueError(f"NMX2 unit {unit}: missing tile")
            command = (header & 0x7fffffff) >> 8
            if tile and header & 16:
                bit = header & 7
                command = (command & ~(1 << bit)) | bank << bit
            command ^= (toggle & tile) << (header & 7)
            expected.update(start=start+tile*period, command_word=command+4*tile*stride)
            if outer > 1 or 'outer_index' in run:
                expected.update(outer_index=tile, outer_count=outer, outer_interval=period,
                                outer_address_step=stride, outer_buffer_toggle=toggle)
            for field, value in expected.items():
                if run.get(field) != str(value):
                    raise ValueError(f"NMX2 unit {unit} run {index}: {field} does not match image")
    if next(records, None) is not None or next(words, None) is not None:
        raise ValueError(f"NMX2 unit {unit}: unexpected trailing words")


def _check_column_runs(raw, rows, runs, directory):
    """Rebuild each variable-width NVX2 record from the two decoded CSVs."""
    columns = {}
    with (directory / "vxm_columns.csv").open(newline="") as f:
        for col in csv.DictReader(f):
            columns.setdefault(int(col["pc"]), []).append(col)
    sources = {"None": 0, "Stream": 1, "Column": 2, "Immediate": 3}
    formats = {"FP32": 0, "BF16": 1}
    offset = 3
    for pc, run in enumerate(runs):
        active = columns.pop(pc, [])
        if (not active or run["isa"] != "NVX2" or int(run["pc"]) != pc
                or int(run["task_rows"]) != rows or int(run["word_offset"]) != offset):
            raise ValueError(f"invalid NVX2 record at PC {pc}")
        indices = [int(col["column"]) for col in active]
        mask = int(run["active_mask"])
        if indices != [i for i in range(16) if mask & (1 << i)] or mask >> 16:
            raise ValueError(f"invalid NVX2 active columns at PC {pc}")
        first = int(active[0]["first_column"])
        packet = [int(run["accept_cycle"]), 2 | int(run["per_token"]), int(run["repeat"]),
                  int(run["interval"]), first, mask]
        for col in active:
            if (int(col["word_offset"]) != offset + len(packet) or int(col["first_column"]) != first
                    or any(col[k] != run[k] for k in ("accept_cycle", "repeat", "interval"))):
                raise ValueError(f"inconsistent NVX2 column offset or timing at PC {pc}")
            control = (int(col["op_code"]) | (formats[col["output_format"]] << 4)
                       | (int(col["emit"]) << 5) | (int(col["output_pair"]) << 6)
                       | (int(col["issue_offset"]) << 9))
            wire, immediates = 0, []
            for operand, shift in (("lhs_", 0), ("rhs_", 14)):
                if int(col[operand + "delay"]):
                    raise ValueError("unsupported NVX2 input delay")
                source = col[operand + "source"]
                wire |= (sources[source] | (int(col[operand + "index"]) << 2)
                         | (formats[col[operand + "format"]] << 6)) << shift
                if source == "Immediate":
                    immediates.append(int(col[operand + "bits"]))
            packet.extend([control, wire, *immediates])
        if (int(run["word_count"]) != len(packet) or
                struct.pack(f"<{len(packet)}I", *packet) != raw[4*offset:4*(offset + len(packet))]):
            raise ValueError(f"NVX2 payload differs from linked image at PC {pc}")
        offset += len(packet)
    if columns or 4 * offset != len(raw):
        raise ValueError("unconsumed NVX2 columns or image words")


def check_native_exports(binary, directory, required, *, task=None):
    with (directory / "native_images.csv").open(newline="") as f:
        stores = list(csv.DictReader(f))
    meta = json.loads((directory / "program.json").read_bytes())
    assert len(stores) == meta["native_image_count"]
    assert sum(int(s["words"]) for s in stores) == meta["native_image_words_32"]
    payloads = set()
    source = binary.read_bytes()
    seen = set()
    mxm_counts = {}
    vxm_count = 0
    mxm_files = {}
    for store in stores:
        kind, unit = store["format"], int(store["unit"])
        assert (kind, unit) not in seen
        seen.add((kind, unit))
        raw = (directory / store["file"]).read_bytes()
        # The runtime serializes both VXM encodings in the same store kind.
        columns = kind == "NVX1" and raw[:4] == b"NVX2"
        assert columns or raw[:4] == kind.encode("ascii")
        payloads.add("NVX2" if columns else kind)
        size = int(store["words"])
        assert len(raw) == int(store["bytes"]) == 4 * size
        # The v43 record starts with kind, physical unit and payload word count.
        header = struct.pack("<III", {"NMX2": 1, "NVX1": 2}[kind], unit, size)
        assert header + raw in source, (binary, store)
        path = directory / store["runs_file"]
        if kind == "NMX2":
            if path not in mxm_files:
                grouped = {}
                with path.open(newline="") as f:
                    for row in csv.DictReader(f):
                        grouped.setdefault(int(row["unit"]), []).append(row)
                mxm_files[path] = grouped
            runs = mxm_files[path].pop(unit, [])
            _check_mxm_runs(raw, unit, runs)
            mxm_counts[str(unit)] = sum(int(r.get("outer_index", 0)) == 0 for r in runs)
        else:
            with path.open(newline="") as f:
                runs = list(csv.DictReader(f))
            rows, count = struct.unpack_from("<II", raw, 4)
            compact = bool(count >> 31)
            count &= 0x7fffffff
            vxm_count += count
            assert count == len(runs)
            if columns:
                _check_column_runs(raw, rows, runs, directory)
                continue
            if compact:
                raw = expand_vxm_templates(raw)
                size = len(raw) // 4
            assert size == 3 + 25 * count
            for i, run in enumerate(runs):
                assert int(run["pc"]) == i and int(run["task_rows"]) == rows
                fields = tuple(int(v) for k, v in run.items() if k not in {"pc", "task_rows"})
                assert fields == struct.unpack_from("<25I", raw, 12 + 100 * i)
    assert required <= payloads, payloads
    if any(mxm_files.values()):
        raise ValueError("NMX2 CSV contains a unit without a corresponding image")
    if task is not None and (mxm_counts != task["mxm_runs_by_unit"] or
                             vxm_count != task["vxm_commands"]):
        raise ValueError("linked native instruction counts differ from the device task manifest")
    return len(stores)


def expand_vxm_templates(raw):
    """Independently reconstruct logical commands from physical NVX1 words."""
    magic, rows, marked, k = struct.unpack_from("<4I", raw)
    n = marked & 0x7fffffff
    if magic != 0x3158564e or not marked >> 31 or not (1 <= k <= n <= 4096 and 1 <= rows <= 32):
        raise ValueError("NVX1 dictionary header")
    cursor = 16 + k*96
    result = bytearray(struct.pack("<III", magic, rows, n))
    seen, last = 0, -1
    while seen < n:
        start, tag = struct.unpack_from("<II", raw, cursor)
        cursor += 8
        index, count = tag & 4095, (tag >> 12) + 1
        if index >= k or seen + count > n or start <= last:
            raise ValueError("NVX1 template call")
        period = 0
        if count > 1:
            period, = struct.unpack_from("<I", raw, cursor)
            cursor += 4
            if not period:
                raise ValueError("NVX1 outer period")
        payload = raw[16+96*index:16+96*(index+1)]
        for j in range(count):
            last = start + j*period
            result.extend(struct.pack("<I", last))
            result.extend(payload)
        seen += count
    if cursor != len(raw):
        raise ValueError("trailing NVX1 words")
    return bytes(result)


def check_raw_macro_target(compiler, kernel, target, folder):
    """Reject incompatible profiles before serializing a device program."""

    base = json.loads(target.read_bytes())
    section = "icu" if "schema_version" in base else "icu_memory"
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        config = Path(temp) / "mismatch.json"
        output = Path(temp) / "invalid.ftlpu"
        for field in ("mem_instruction_bits", "mxm_instruction_bits",
                      "vxm_instruction_bits", "sxm_instruction_bits", "macro_encoding_version"):
            bad = dict(base)
            bad[section] = dict(base.get(section, {}))
            bad[section][field] = 99 if field == "macro_encoding_version" else 128
            config.write_text(json.dumps(bad), encoding="utf-8")
            result = subprocess.run([compiler, "--input", kernel, "--input-stage", "kernel",
                                     "--target-config", config, "--require-resolved-handoffs",
                                     "--icu-compression", "raw-macro", "--output", output],
                                    capture_output=True)
            error = result.stderr + result.stdout
            assert result.returncode and not output.exists(), field
            assert any(token in error for token in (b"raw-macro ICU widths", b"NMX2 requires 32-bit",
                                                     field.encode("ascii"))), (field, error[-500:])
