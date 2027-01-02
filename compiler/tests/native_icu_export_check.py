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


def _check_nvx3(raw, rows, runs):
    offset = 3
    for i, run in enumerate(runs):
        assert int(run["pc"]) == i and int(run["task_rows"]) == rows and run["isa"] == "NVX3"
        start, header = struct.unpack_from("<II", raw, offset * 4)
        assert start == int(run["accept_cycle"])
        if header >> 31:
            _, _, flags, low, high, *immediate = struct.unpack_from("<13I", raw, offset*4)
            assert int(run["global"]) == flags & 32767
            assert int(run["phase"]) == flags >> 19 and int(run["flags"]) == (flags >> 16) & 7
            assert int(run["per_token"]) == (header >> 30) & 1
            assert int(run["repeat"]) == header & 1023 and int(run["interval"]) == (header >> 10) & 255
            assert int(run["immediate_mask"]) == (header >> 22) & 255
            active = int(run["active_mask"])
            length = 2 << ((flags >> 12) & 3)
            for q in range(8):
                assert immediate[q] == int(run[f"immediate{q}"])
                enabled = (header >> (18 + q//2)) & 1
                assert enabled == (active >> q) & 1
                slot = ((low, high)[q//4] >> (8*(q%4))) & 255
                op, mux = slot & 15, slot >> 4
                assert op <= 9 and (op <= 5 or q%4 == (1 if op == 6 else 3))
                word = (38 if op == 9 else op - int(op >= 7)) | (mux << (3 if q%2 or q%length == 0 else 5))
                assert word == int(run[f"Q{q}"]) and (enabled or not slot)
            offset += 13
        else:
            assert int(run["word_offset"]) == offset and int(run["word_count"]) >= 2
            offset += int(run["word_count"])
    assert 4*offset == len(raw)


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
        assert kind in {"NVX3", "NMX2"} and raw[:4] == kind.encode("ascii")
        payloads.add(kind)
        size = int(store["words"])
        assert len(raw) == int(store["bytes"]) == 4 * size
        # The v43 record starts with kind, physical unit and payload word count.
        header = struct.pack("<III", {"NMX2": 1, "NVX3": 2}[kind], unit, size)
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
            _check_nvx3(expand_vxm_templates(raw) if compact else raw, rows, runs)
    assert required <= payloads, payloads
    if any(mxm_files.values()):
        raise ValueError("NMX2 CSV contains a unit without a corresponding image")
    if task is not None and (mxm_counts != task["mxm_runs_by_unit"] or
                             vxm_count != task["vxm_commands"]):
        raise ValueError("linked native instruction counts differ from the device task manifest")
    return len(stores)


def expand_vxm_templates(raw):
    """Independently reconstruct logical commands from physical NVX3 words."""
    magic, rows, marked, k = struct.unpack_from("<4I", raw)
    n = marked & 0x7fffffff
    if magic != 0x3358564e or not marked >> 31 or not (1 <= k <= n <= 4096 and 1 <= rows <= 32):
        raise ValueError("NVX3 dictionary header")
    cursor = 16 + k*48
    result = bytearray(struct.pack("<III", magic, rows, n))
    seen, last = 0, -1
    while seen < n:
        start, tag = struct.unpack_from("<II", raw, cursor)
        cursor += 8
        index, count = tag & 4095, (tag >> 12) + 1
        if index >= k or seen + count > n or start <= last:
            raise ValueError("NVX3 template call")
        period = 0
        if count > 1:
            period, = struct.unpack_from("<I", raw, cursor)
            cursor += 4
            if not period:
                raise ValueError("NVX3 outer period")
        payload = raw[16+48*index:16+48*(index+1)]
        for j in range(count):
            last = start + j*period
            result.extend(struct.pack("<I", last))
            result.extend(payload)
        seen += count
    if cursor != len(raw):
        raise ValueError("trailing NVX3 words")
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
