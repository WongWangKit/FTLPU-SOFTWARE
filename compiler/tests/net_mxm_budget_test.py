"""Exercise the full-to-net window accounting and the integer MXM budget."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from lpu32_trace_utilization import aggregate, measure, measure_model_compute, net_mxm_budget


class NetMxmBudget(unittest.TestCase):
    def test_replay_and_aggregate_use_the_saved_topology(self):
        stages = {}
        for sides, slots in ((1, 8), (2, 16)):
            with self.subTest(slots=slots), tempfile.TemporaryDirectory() as folder:
                path = Path(folder)
                with (path / "runtime.pipeline.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow("start end resource detail inner_count inner_interval outer_count outer_interval skip_first".split())
                    writer.writerow([0, 10, "Session.Invocation", "", 1, 0, 1, 0, 0])
                    writer.writerow([0, 5, "MXM.E0.Compute", "", 1, 0, 1, 0, 0])
                    writer.writerow([5, 10, f"VXM.C{slots-1}", "native arithmetic add", 1, 0, 1, 0, 0])
                expected = measure_model_compute(path, 10, sides, 16, {"test": 80}, vxm_slots=slots)
                saved = expected.copy()
                if slots == 8:
                    del saved["vxm_control_slots"]  # Legacy LPU32 summary.
                summary = dict(status="passed", runtime=dict(output_ready_cycle=10), compute_utilization=saved)
                (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
                result = stages[slots] = measure(path)
                self.assertEqual(result, expected)
                combined = aggregate({"a": result, "b": result}, 30, (0, 25))
                self.assertEqual(combined["period_cycles"], 20)
                for key, count in (("mxm", 2 * sides), ("vxm", slots)):
                    self.assertEqual(combined[key], 10 / (count * 20))
                    self.assertEqual(combined["input_to_output_ready"][key], 10 / (count * 25))
                    self.assertEqual(combined["compute_window"][key], 10 / (count * 20))
        for pair in (stages, dict(reversed(stages.items()))):
            with self.assertRaisesRegex(ValueError, "topology"):
                aggregate(pair, 20)

    def test_invocation_union_and_genuinely_idle_page_wait(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with (path / "runtime.pipeline.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow("start end resource detail inner_count inner_interval outer_count outer_interval skip_first".split())

                def emit(name, start, end, detail=""):
                    writer.writerow([start, end, name, detail, 1, 0, 1, 0, 0])

                emit("C2C.HostInput", 0, 5)
                emit("Session.Invocation", 5, 20)
                emit("Session.Invocation", 18, 28)
                emit("ICU.PageReadyWait", 5, 10)
                emit("VXM.C0", 8, 9, "native arithmetic add")
                for name in ["E0", "E1", "W0", "W1"]:
                    emit(f"MXM.{name}.Compute", 9, 26)
                emit("C2C.Diagnostic", 28, 35)

            usage = measure_model_compute(path, 28, 2, 16, {"test": 1088})
            net = usage["compute_window"]
            self.assertEqual(net["invocation_cycles"], 23)
            self.assertEqual(net["idle_page_wait_cycles"], 3)
            self.assertEqual(net["cycles"], 20)
            self.assertEqual(net["mxm_slot_cycles"], 68)
            self.assertEqual(net["vxm_slot_cycles"], 1)
            self.assertAlmostEqual(usage["mxm"], 17/28)
            self.assertEqual(net["mxm"], .85)
            self.assertTrue(net_mxm_budget(usage, 85)["meets_net_target"])
            self.assertEqual(net_mxm_budget(usage, 86)["excess_net_cycles"], 1)
            with self.assertRaises(ValueError):
                net_mxm_budget(usage, 0)


if __name__ == "__main__":
    unittest.main()
