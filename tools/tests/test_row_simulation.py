"""Host dispatch and observed device counters for both package trace modes."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_evidence import MissingEvidence
from package_execution import simulation_options, task_counters


def hardware(per_side):
    return {"topology": {"hemispheres": 2, "tiles_per_slice": 20, "lanes_per_tile": 16},
            "throughput": {"mxms_per_hemisphere": per_side}, "vxm": {"alus": 16}}


def task(i, uploads, downloads, aliases=0):
    return (f"completed task {i} device_aliases={aliases} device_copies=0 "
            f"host_uploads={uploads} host_downloads={downloads} host_operations=0\n")


class SimulationOptions(unittest.TestCase):
    def test_formal_defaults_use_actual_mxm_count(self):
        for count, threads in ((1, "2"), (2, "4"), (4, "4")):
            options = simulation_options(hardware(count), {})
            self.assertEqual(options["FTLPU_SIM_MXM_THREADS"], threads)
            self.assertEqual(options["FTLPU_PACKAGE_TRACE"], "full")
            self.assertEqual(options["FTLPU_FILE_RUNNER_SXM_ARCHITECTURE"], "fifo")
            self.assertEqual(options["FTLPU_WEIGHT_DDR_LAYOUT"], "AUTO")

    def test_no_unrelated_environment_overrides(self):
        env = {"FTLPU_PACKAGE_TRACE": "off", "FTLPU_SIM_MXM_THREADS": "1",
               "FTLPU_WEIGHT_DDR_LAYOUT": "CUSTOM", "FTLPU_DISABLE_PLANAR_INPUT_BATCH": "1"}
        opts = simulation_options(hardware(2), env)
        self.assertNotIn("FTLPU_DISABLE_PLANAR_INPUT_BATCH", opts)
        self.assertEqual(opts["FTLPU_WEIGHT_DDR_LAYOUT"], "AUTO")
        self.assertEqual(opts["FTLPU_SIM_MXM_THREADS"], "1")
        self.assertEqual(opts["FTLPU_PACKAGE_TRACE"], "off")
        opts = simulation_options(hardware(2), env, "full", 3)
        self.assertEqual(opts["FTLPU_SIM_MXM_THREADS"], "3")
        self.assertEqual(opts["FTLPU_PACKAGE_TRACE"], "full")

    def test_invalid_host_options(self):
        for value in (True, -1, 0, 5, " -1", "1.0", "４", "4x", "", "1"*20):
            with self.subTest(value=value), self.assertRaises(MissingEvidence):
                simulation_options(hardware(2), {}, threads=value)
        with self.assertRaises(MissingEvidence):
            simulation_options(hardware(2), {"FTLPU_PACKAGE_TRACE": "none"})


class PackageExecution(unittest.TestCase):
    def setUp(self):
        self.session = {"format": "row-session-v1", "calls": [{}, {}],
                        "uploads": [{"image": 0}, {"image": 0}, {"image": 1}],
                        "reuses": [{"to": 1}]}
        self.log = "started\n" + task(0, 2, 1) + task(1, 3, 2, 1)

    def test_reuses_and_cumulative_counts(self):
        result = task_counters(self.log, session=self.session, task_count=2)
        self.assertEqual([x["device_aliases"] for x in result], [0, 1])
        self.assertEqual([x["host_uploads"] for x in result], [2, 3])

    def test_no_early_download_for_dependent_invocations(self):
        task_counters(task(0, 2, 0) + task(1, 2, 1), single_result=True)
        for invalid in (self.log, task(0, 2, 0), task(0, 2, 2)):
            with self.subTest(invalid=invalid), self.assertRaises(MissingEvidence):
                task_counters(invalid, single_result=True)

    def test_refuse_host_math_copy_or_lost_handoff(self):
        for wrong in (self.log.splitlines()[1], self.log + task(2, 3, 3, 1),
                      self.log.replace("task 1", "task 3"),
                      self.log.replace("host_operations=0", "host_operations=1"),
                      self.log.replace("device_copies=0", "device_copies=1"),
                      self.log.replace("host_downloads=2", "host_downloads=1"),
                      self.log.replace("host_uploads=3", "host_uploads=4"),
                      self.log.replace("device_aliases=1", "device_aliases=0"),
                      self.log.replace("host_operations=0", "host_operations=0 host_operations=0")):
            with self.subTest(wrong=wrong), self.assertRaises(MissingEvidence):
                task_counters(wrong, session=self.session, task_count=2)


if __name__ == "__main__":
    unittest.main()
