"""Actual clock definitions and error handling for either kind of row program."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from row_timing import capacity, combined, raw_timing


class RowTiming(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.units = capacity({"topology": {"tiles_per_slice": 2, "lanes_per_tile": 4, "hemispheres": 2},
                               "throughput": {"mxms_per_hemisphere": 1}, "vxm": {"alus": 8}})
        self.task = dict(call=0, logical_mac_factors=[3, 4, 6, 3], terminal_output=True)
        self.events = [
            ("C2C.HostInput", 7, 10, ""),
            ("Session.Invocation", 10, 25, ""),
            ("MXM.E0.Compute", 11, 17, ""),
            ("MXM.W0.Compute", 12, 15, ""),
            ("VXM.C0", 13, 20, "native arithmetic add"),
            ("VXM.C1", 11, 24, "Bypass chain_depth=1"),
            ("ICU.PageReadyWait", 14, 23, ""),
            ("C2C.HostOutput", 25, 30, ""),
        ]

    def read(self, *tasks):
        with (self.root / "runtime.pipeline.csv").open("w", newline="") as f:
            rows = csv.writer(f)
            rows.writerow(["resource", "start", "end", "detail", "inner_count",
                           "outer_count", "inner_interval", "outer_interval", "skip_first"])
            for event in self.events:
                rows.writerow([*event, 1, 1, 0, 0, 0])
        return raw_timing(self.root, tasks, self.units)

    def test_bypass_and_overlapping_wait(self):
        row = self.read(self.task)
        self.assertEqual((row["elapsed"], row["net"], row["pure_wait"]), (18, 12, 3))
        self.assertEqual((row["mxm_slots"], row["vxm_slots"], row["all_mxm"], row["mxm_vxm"]),
                         (9, 7, 3, 4))
        combined_rows = combined([dict(row, terminal=False), row, row], self.units)
        self.assertEqual(combined_rows["input_to_output_ready"]["cycles"], 64)
        self.assertEqual(combined_rows["independent_stripes"]["cycles"], 59)
        self.assertEqual(combined_rows["compute_window"]["cycles"], 36)
        self.assertEqual(combined_rows["diagnostic_readback"], 5)
        self.assertEqual(combined_rows["input_to_output_ready"]["useful_mac"], 648 / (2*64*64))

    def test_joined_internal_output(self):
        self.events.extend((row, a+23, b+23, detail) for row, a, b, detail in list(self.events))
        first = dict(self.task, terminal_output=False)
        row = self.read(first, dict(first, call=1))
        self.assertEqual((row["elapsed"], row["internal_download"], row["net"]), (41, 5, 24))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            combined([row], self.units)

    def test_missing_invocation_and_activity_after_output(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            self.read(self.task, dict(self.task, call=1))
        self.events.append(("MXM.E0.Compute", 25, 26, ""))
        with self.assertRaisesRegex(ValueError, "outside"):
            self.read(self.task)
        self.events[-1] = ("C2C.HostOutput", 10, 11, "")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.read(self.task)
        self.events[-1] = ("Session.Invocation", 24, 25, "")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.read(self.task)

    def test_invalid_receipts_and_intervals(self):
        for fields in (dict(logical_mac_factors=[0, 1, 1, 1]), dict(terminal_output=1),
                       dict(logical_mac_factors=[4, 8, 8, 3])):
            with self.assertRaises(ValueError):
                self.read(dict(self.task, **fields))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.read(self.task, self.task)
        self.events.append(("MXM.W0.Compute", 8, 9, ""))
        with self.assertRaisesRegex(ValueError, "outside"):
            self.read(self.task)
        self.events = self.events[:-2]
        with self.assertRaisesRegex(ValueError, "output"):
            self.read(self.task)


if __name__ == "__main__":
    unittest.main()
