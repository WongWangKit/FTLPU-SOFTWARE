"""Check exported native stores directly against a serialized launch image."""
import csv
import json
import struct
import subprocess
import tempfile
from pathlib import Path


def check_native_exports(binary, directory, required):
    with (directory / "native_images.csv").open(newline="") as f:
        stores = list(csv.DictReader(f))
    meta = json.loads((directory / "program.json").read_bytes())
    assert len(stores) == meta["native_image_count"]
    assert sum(int(s["words"]) for s in stores) == meta["native_image_words_32"]
    assert required <= {s["format"] for s in stores}, stores
    source = binary.read_bytes()
    seen = set()
    for store in stores:
        kind, unit = store["format"], int(store["unit"])
        assert (kind, unit) not in seen
        seen.add((kind, unit))
        raw = (directory / store["file"]).read_bytes()
        assert raw[:4] == kind.encode("ascii")
        size = int(store["words"])
        assert len(raw) == int(store["bytes"]) == 4 * size
        # The v43 record starts with kind, physical unit and payload word count.
        header = struct.pack("<III", {"NMX2": 1, "NVX1": 2}[kind], unit, size)
        assert header + raw in source, (binary, store)
        with (directory / store["runs_file"]).open(newline="") as f:
            runs = list(csv.DictReader(f))
        if kind == "NMX2":
            assert struct.unpack_from("<I", raw, 12)[0] == unit
            indices = [int(r["run"]) for r in runs if int(r["unit"]) == unit]
            assert indices and indices == list(range(len(indices)))
        else:
            rows, count = struct.unpack_from("<II", raw, 4)
            assert count == len(runs) and size == 3 + 25 * count
            for i, run in enumerate(runs):
                assert int(run["pc"]) == i and int(run["task_rows"]) == rows
                fields = tuple(int(v) for k, v in run.items() if k not in {"pc", "task_rows"})
                assert fields == struct.unpack_from("<25I", raw, 12 + 100 * i)
    return len(stores)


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
