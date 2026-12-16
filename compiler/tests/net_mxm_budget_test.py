"""Exercise the full-to-net window accounting and the integer MXM budget."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from lpu32_trace_utilization import measure_model_compute, net_mxm_budget


class NetMxmBudget(unittest.TestCase):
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
