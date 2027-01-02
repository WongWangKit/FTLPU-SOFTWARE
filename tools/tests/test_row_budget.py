"""Independent tiny enumeration and real row report invariants."""
import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import row_budget as budget
from row_timing import combined_activity, fixed_work_bounds, stage_timing

UNITS = dict(mxms=2, vxm_slots=4, macs_per_mxm_cycle=16)


def launch(tag, x, v, terminal=False):
    return dict(role=tag, timing=dict(
        launches=1, calls=1, logical_macs=x*8, start=2, ready=11, elapsed=9,
        outside_calls=2, internal_download=0, pure_wait=1, net=6, terminal=terminal,
        trailing_download=4, mxm_slots=x, vxm_slots=v, all_mxm=0, mxm_vxm=0),
        activity=dict(mxm_only=x, vxm_only=(v+3)//4, simultaneous=0,
                      neither_net=6-x-(v+3)//4, pure_wait=1, dma_in_flight=0,
                      dma_with_arithmetic=0, dma_with_pure_wait=0, dma_with_neither_net=0))


class TargetLimits(unittest.TestCase):
    def test_independent_launch_rounding(self):
        # A tail must still have a cycle of its own, even when the
        # adjacent launch does not fill all the slots in its tail.
        for xs in [(0, 1), (3, 2), (4, 0)]:
            for a, b in itertools.product(range(10), repeat=2):
                for cycles in range(8):
                    possible = [min(a, 4*i)+min(b, 4*(cycles-i))
                                for i in range(cycles+1)
                                if 2*i >= xs[0] and 2*(cycles-i) >= xs[1]]
                    expect = a+b-max(possible) if possible else None
                    self.assertEqual(budget._minimum_reduction(list(zip(xs, [a,b])), UNITS, cycles),
                                     expect, (xs, a, b, cycles))

    def test_target_and_distinct_clocks(self):
        steps = [launch("a", 3, 9), launch("b", 1, 9, True)]
        r = budget.diagnose(steps, UNITS, "50")
        t = r["total"]
        self.assertEqual(t["allowed_cycles"], 4)
        self.assertEqual(t["arithmetic_min_cycles"], 6)
        self.assertEqual(t["min_vxm_slots_to_eliminate_net"], 2)
        self.assertIsNone(t["min_vxm_slots_with_overhead_fixed"])
        self.assertEqual(t["full_cycles_to_recover"], 18)
        self.assertEqual(t["net_cycles_to_recover"], 8)
        self.assertEqual(t["outside_and_handoffs"], 8)
        self.assertEqual(t["pure_wait"], 2)
        self.assertAlmostEqual(t["full_mxm_no_pure_wait"], 4/40)
        self.assertAlmostEqual(r["stages"]["a"]["whole_net_mxm_if_only_this_stage_ideal"], 4/18)
        self.assertEqual(r["timing"]["diagnostic_readback"], 4)
        self.assertIsNone(budget.diagnose(steps, UNITS, "100")["total"]["min_vxm_slots_to_eliminate_net"])
        self.assertEqual(budget.diagnose(steps, UNITS, "12.5")["total"]["min_vxm_slots_with_overhead_fixed"], 0)

    def test_invalid_and_vector_only(self):
        steps = [launch("vector", 0, 9, True)]
        result = budget.diagnose(steps, UNITS, "85")
        self.assertIsNone(result["total"]["min_vxm_slots_to_eliminate_net"])
        for rate in ("12%", "0", "100.1", "nan", "-50", "1e8"):
            with self.assertRaises(ValueError):
                budget.diagnose(steps, UNITS, rate)

    def test_rollup_tampering(self):
        steps = [launch("a", 3, 9, True)]
        result = budget.diagnose(steps, UNITS, "33.333")
        record = dict(launches=steps, timing=result["timing"], activity=combined_activity(steps),
                      stage_timing=stage_timing(steps, UNITS), fixed_work_bounds=fixed_work_bounds(steps, UNITS))
        self.assertEqual(budget.from_execution(record, "33.333"), result)
        for key in ("stage_timing", "activity", "fixed_work_bounds"):
            with self.assertRaises(ValueError):
                budget.from_execution({**record, key: {}}, "33.333")


if __name__ == "__main__":
    unittest.main()
