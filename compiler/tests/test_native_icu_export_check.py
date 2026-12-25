"""Audit command records in isolation. Run with python -B compiler/tests/test_native_icu_export_check.py."""
import csv
import json
from pathlib import Path
import struct
import tempfile
import unittest

from native_icu_export_check import check_native_exports


class NativeExportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root / "test.ftlpu"
        self.task = {"mxm_runs_by_unit": {"2": 2}, "vxm_commands": 0}
        # Minimal export fixture. First descriptor uses defaults, second has
        # all optional fields, including a negative signed address step.
        header = struct.pack("<4s11I", b"NMX2", 3, 1, 2, 48, 0, 1, 2, 3, 4, 5, 2)
        self.raw = header + struct.pack("<6Ii", 0x1000, 5, 0x21fc, 9, 3, 2, -1)
        self.rows = [
            [2, 0, "compute", 5, 1, 1, 16, 0, 0, 0, 3, 1, 48, 0],
            [2, 1, "backend", 9, 3, 2, 33, -1, 1, 1, 3, 1, 48, 0],
        ]

    def audit(self):
        size = len(self.raw) // 4
        self.image.write_bytes(struct.pack("<III", 1, 2, size) + self.raw)
        (self.root / "mxm.bin").write_bytes(self.raw)
        (self.root / "program.json").write_text(json.dumps(
            dict(native_image_count=1, native_image_words_32=size)))
        (self.root / "native_images.csv").write_text(
            "file,format,unit,words,bytes,runs_file\n"
            f"mxm.bin,NMX2,2,{size},{len(self.raw)},runs.csv\n")
        with (self.root / "runs.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow("unit run stream start count interval command_word address_step "
                            "per_token task_weight_buffer rows weight_buffer result_stream weight_q_stream".split())
            writer.writerows(self.rows)
        return check_native_exports(self.image, self.root, {"NMX2"}, task=self.task)

    def test_column_payload_in_vxm_store(self):
        # NVX1 is the runtime store ID. The payload contains a column run
        # with a stream input and one immediate literal.
        raw = struct.pack("<4s11I", b"NVX2", 1, 1, 9353, 2, 320, 1, 15, 1,
                          18947, 49217, 3212836864)
        self.image.write_bytes(struct.pack("<III", 2, 0, 12) + raw)
        (self.root / "vxm.bin").write_bytes(raw)
        (self.root / "program.json").write_text(json.dumps(
            dict(native_image_count=1, native_image_words_32=12)))
        (self.root / "native_images.csv").write_text(
            "file,format,unit,words,bytes,runs_file\nvxm.bin,NVX1,0,12,48,runs.csv\n")
        (self.root / "runs.csv").write_text(
            "pc,accept_cycle,per_token,active_mask,repeat,interval,task_rows,isa,word_offset,word_count\n"
            "0,9353,0,1,320,1,1,NVX2,3,9\n")
        data = ("pc,word_offset,accept_cycle,first_column,column,op_code,issue_offset,output_format,"
                "emit,output_pair,repeat,interval,lhs_source,lhs_index,lhs_format,lhs_bits,lhs_delay,"
                "rhs_source,rhs_index,rhs_format,rhs_bits,rhs_delay\n"
                "0,9,9353,15,0,3,37,FP32,0,0,320,1,Stream,0,BF16,0,0,Immediate,0,FP32,3212836864,0\n")
        columns = self.root / "vxm_columns.csv"
        columns.write_text(data)
        self.assertEqual(check_native_exports(self.image, self.root, {"NVX2"}), 1)
        with self.assertRaises(AssertionError):
            check_native_exports(self.image, self.root, {"NVX1"})
        for value in ("3212836864", "9353", "37"):
            columns.write_text(data.replace(value, "7"))
            with self.assertRaises(ValueError):
                check_native_exports(self.image, self.root, {"NVX2"})

    def test_signed_step_and_defaults(self):
        self.assertEqual(self.audit(), 1)

    def test_changed_column(self):
        for column, original in enumerate(self.rows[1]):
            with self.subTest(column=column):
                self.rows[1][column] = 9 if original != 9 else 10
                with self.assertRaises(ValueError):
                    self.audit()
                self.rows[1][column] = original

    def test_missing_last_run(self):
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.audit()

    def test_orphan_unit(self):
        self.rows.append([3] + self.rows[0][1:])
        with self.assertRaisesRegex(ValueError, "without a corresponding image"):
            self.audit()

    def test_bad_length(self):
        original = self.raw
        for raw in (original[:-4], original + bytes(4), original[:24]):
            self.raw = raw
            with self.assertRaises(ValueError):
                self.audit()

    def test_wrong_manifest(self):
        for counts, commands in [({"0": 2}, 0), ({"2": 1}, 0), ({"2": 2}, 1)]:
            self.task = {"mxm_runs_by_unit": counts, "vxm_commands": commands}
            with self.assertRaisesRegex(ValueError, "manifest"):
                self.audit()


if __name__ == "__main__":
    unittest.main()
