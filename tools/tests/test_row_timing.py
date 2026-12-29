"""Actual clock definitions and error handling for either kind of row program."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from row_timing import capacity, combined, combined_activity, fixed_work_bounds, raw_timing, stage_timing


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

    def test_activity_keeps_banks_and_windows_separate(self):
        # DMA detail uses a different origin. The two 8-cycle transfers
        # cover [11,19) and [16,24), with the first also reported on West.
        a = "first_dma_cycle=105 transport_ready=113"
        b = "first_dma_cycle=110 transport_ready=118"
        self.events.extend([("C2C.E.Prefetch", 12, 19, a),
                            ("C2C.W.Prefetch", 12, 19, a),
                            ("C2C.W.Prefetch", 17, 24, b),
                            ("C2C.E.Prefetch", 10, 25, "transport_ready=119")])
        previous = self.read(self.task)
        activity = {}
        now = raw_timing(self.root, [self.task], self.units, activity=activity)
        self.assertEqual(previous, now)
        self.assertEqual(activity, dict(mxm_only=2, vxm_only=3, simultaneous=4,
                                        neither_net=3, pure_wait=3,
                                        observed_prefetch_records=3, unmarked_prefetch_records=1,
                                        dma_in_flight=13, dma_with_arithmetic=9,
                                        dma_with_pure_wait=3, dma_with_neither_net=1))
        launch = dict(activity=activity, timing=now)
        self.assertEqual(combined_activity([launch, launch]), {k: 2*v for k, v in activity.items()})
        with self.assertRaisesRegex(ValueError, "activity"):
            combined_activity([dict(launch, activity=dict(activity, simultaneous=0))])
        with self.assertRaisesRegex(ValueError, "DMA"):
            combined_activity([dict(launch, activity=dict(activity, dma_in_flight=15))])

    def test_stage_timing_counts_only_the_last_download_as_diagnostic(self):
        self.read(self.task)
        activity = {}
        row = raw_timing(self.root, [self.task], self.units, activity=activity)
        middle = dict(row, calls=2, terminal=False, internal_download=2)
        earlier = dict(role="out", timing=row, activity=activity)
        context = dict(role="context", timing=middle, activity=activity)
        actual = stage_timing([earlier, context, earlier], self.units)
        self.assertEqual(set(actual), {"context", "out"})
        for key, (elapsed, uploads, downloads) in {"out": (41, 6, 5), "context": (23, 1, 7)}.items():
            stage = actual[key]
            self.assertEqual(stage["input_to_output_ready"]["cycles"], elapsed)
            self.assertEqual((stage["input_and_setup"], stage["output_transfers"]), (uploads, downloads))
            self.assertEqual(stage["compute_window"]["cycles"] + uploads + downloads + stage["pure_wait"],
                             elapsed)
            self.assertEqual(stage["activity"]["simultaneous"], 4 * stage["launches"])
            self.assertEqual(stage["input_to_output_ready"]["mxm"], stage["mxm_slots"] / (2 * elapsed))
            self.assertEqual(stage["calls"], 2)
        with self.assertRaisesRegex(ValueError, "missing row stage"):
            stage_timing([dict(earlier, role="")], self.units)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            stage_timing([earlier, context], self.units)

    def test_bound_keeps_irregular_launch_boundaries(self):
        def step(role, x, v):
            return dict(role=role, timing=dict(mxm_slots=x, vxm_slots=v, net=20))
        # The two independent launches need at least 5 and 4 cycles,
        # even though pooling their slots would only suggest 5 cycles.
        a, b = step("k", 9, 1), step("k", 1, 25)
        c = step("context", 0, 9)
        limits = fixed_work_bounds([a, b, c], self.units)
        self.assertEqual(limits["stages"]["k"]["min_cycles"], 9)
        self.assertEqual(limits["stages"]["context"]["max_net_mxm"], 0)
        self.assertEqual(limits["aggregate"]["min_cycles"], 11)
        self.assertEqual(limits["aggregate"]["max_net_mxm"], 10 / 22)
        self.assertEqual(limits["aggregate"]["max_net_vxm"], 35 / 88)
        for step_bad in (step("k", 41, 1), step("q", 1, 161), step("v", 0, 0),
                         step("o", 3, -1), step("", 1, 1), step("k", True, 2)):
            with self.assertRaises(ValueError):
                fixed_work_bounds([step_bad], self.units)
        with self.assertRaises(ValueError):
            fixed_work_bounds([a], dict(self.units, mxms=0))

    def test_repeated_dma_respects_skip_first_and_wait_markers(self):
        self.read(self.task)
        with (self.root / "runtime.pipeline.csv").open("a", newline="") as f:
            csv.writer(f).writerow(["C2C.E.Prefetch", 10, 12,
                                    "first_dma_cycle=50 transport_ready=52", 2, 2, 3, 8, 1])
        counts = {}
        raw_timing(self.root, [self.task], self.units, activity=counts)
        # [13,15), [18,20) and [21,23) after skipping the first interval.
        self.assertEqual((counts["dma_in_flight"], counts["dma_with_arithmetic"],
                          counts["dma_with_pure_wait"]), (6, 4, 2))
        self.assertEqual(counts["observed_prefetch_records"], 1)

    def test_missing_or_invalid_dma_evidence(self):
        self.read(self.task)
        counts = {}
        raw_timing(self.root, [self.task], self.units, activity=counts)
        self.assertEqual(counts["dma_in_flight"], 0)
        self.assertEqual(counts["pure_wait"], 3)
        for detail in ("first_dma_cycle=20", "first_dma_cycle=20 transport_ready=17",
                       "first_dma_cycle=0 transport_ready=99"):
            self.events.append(("C2C.E.Prefetch", 11, 18, detail))
            self.read(self.task)
            with self.assertRaisesRegex(ValueError, "DMA"):
                raw_timing(self.root, [self.task], self.units, activity={})
            self.events.pop()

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
