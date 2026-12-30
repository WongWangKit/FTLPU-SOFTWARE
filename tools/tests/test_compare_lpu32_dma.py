"""Timing and state acceptance checks using synthetic traces, without a device."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tools'), str(ROOT/'compiler/tests')]
from compare_lpu32_dma import check_runtime, timeline
from qwen2_5_native_cache_test import compare, verify


class TraceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'pipeline.csv'
        with self.path.open('w', newline='') as file:
            stream = csv.writer(file)
            stream.writerow('start end resource detail pattern inner_count inner_interval outer_count outer_interval skip_first'.split())

            def add(start, end, resource, detail='', repeat=1, interval=0):
                stream.writerow([start, end, resource, detail, 'repeat' if repeat > 1 else 'single',
                                 repeat, interval, 1, 0, 0])
            add(12, 22, 'C2C.HostInput')
            add(22, 27, 'C2C.E.Prefetch')
            add(23, 27, 'C2C.W.Prefetch')
            add(27, 50, 'Session.Invocation')
            add(27, 32, 'ICU.ImemLoadWait')
            add(27, 31, 'ICU.ProgramLoad')
            add(31, 32, 'ICU.ProgramStart')
            add(32, 40, 'ICU.PageReadyWait')
            add(32, 33, 'VXM.C15', 'layer native arithmetic add', 3, 2)
            add(32, 40, 'VXM.C1', 'bypass chain_depth=1')
            add(36, 38, 'MXM.W0.Compute')
            add(50, 53, 'C2C.StatePageOut')
            add(53, 62, 'C2C.HostOutput')

    def test_wait_uses_unions_and_preserves_alu_overlap(self):
        totals, wall, net = timeline(self.path)
        self.assertEqual((totals['total'], totals['net']), (41, 19))
        self.assertEqual((totals['page_wait'], totals['idle_page_wait']), (8, 4))
        self.assertEqual((totals['startup'], totals['diagnostic_readback']), (5, 9))
        self.assertEqual((totals['weights_outside'], totals['unclassified']), (5, 0))
        self.assertEqual(net['vxm_slot_cycles'], 3)
        self.assertEqual(wall['vxm'], 3/(16*41))
        self.assertAlmostEqual(net['mxm'], 2/(2*19))

    def test_retention_is_part_of_output_not_an_extra_wait(self):
        store = self.path.with_suffix('.tsv')
        store.write_text('batch_start\tbatch_end\n56\t62\n56\t62\n')
        totals, _, _ = timeline(self.path, store)
        self.assertEqual((totals['total'], totals['state_out']), (50, 9))
        self.assertEqual((totals['internal_readback'], totals['diagnostic_readback']), (3, 0))
        self.assertEqual(totals['unclassified'], 0)
        store.write_text('batch_start\tbatch_end\n56\t63\n')
        with self.assertRaisesRegex(ValueError, 'DDR store bounds'):
            timeline(self.path, store)

    def test_program_geometry_changes_capacity_not_slot_count(self):
        _, wall, net = timeline(self.path, mxms_per_hemisphere=2)
        self.assertEqual(net["mxm_slot_cycles"], 2)
        self.assertEqual(wall["mxm"], 2 / (4 * 41))
        self.assertEqual(net["mxm"], 2 / (4 * 19))
        self.assertEqual(net["vxm"], 3 / (16 * 19))

    def test_reject_missing_launch_evidence(self):
        self.path.write_text(self.path.read_text().replace('ICU.ProgramStart', 'removed'))
        with self.assertRaisesRegex(ValueError, 'image load'):
            timeline(self.path)

    def test_each_stage_must_use_the_original_target(self):
        stage = ('host_operations=0 state_page_ins=0 state_page_outs=0 sxm_architecture=mem-buffered '
                 'lpu_clock_hz=500000000 ddr_peak_bytes_per_second=51200000000\n')
        check_runtime(stage * 2, 2, 0)
        for original, replacement in [('mem-buffered', 'fifo'), ('51200000000', '25600000000'),
                                      ('host_operations=0', 'host_operations=1')]:
            with self.subTest(original=original), self.assertRaises(ValueError):
                check_runtime(stage + stage.replace(original, replacement), 2, 0)


class NativeCacheTests(unittest.TestCase):
    def test_zero_and_nonfinite(self):
        data = np.zeros(256, dtype='<u2')
        with self.assertRaisesRegex(ValueError, 'all-zero'):
            compare(data, data, len(data), hidden=True)
        data[0] = 0x7fc0
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            compare(data, data, len(data))

    @patch("qwen2_5_native_cache_test.native_cache")
    def test_history_cannot_dilute_new_values(self, native_cache):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'fixture').mkdir()
            x = np.full(1536, 0x3f80, dtype='<u2')
            native_cache.return_value = {name: x[:256] for name in ('key', 'value')}
            x.tofile(folder/'result.0.bin')
            x.tofile(folder/'fixture/golden.bf16.bin')
            for kind in ('key', 'value'):
                state = np.zeros((256, 256), dtype='<u2')
                state[:32] = 0x3f80
                state.tofile(folder/f'previous.state.kv.{kind}.bin')
                state[32] = 0x3f80
                state.tofile(folder/f'result.state.kv.{kind}.bin')
                state[:33].tofile(folder/f'fixture/golden.{kind}.bf16.bin')
            _, states = verify(folder, folder/'previous')
            self.assertEqual(states['key_cache']['values'], 256)
            for row, bits, error in [(0, 0x4040, 'prefix'), (32, 0x4040, 'numerical mismatch'),
                                     (32, 0x3f81, 'native BF16 mismatch'), (33, 1, 'tail')]:
                bad = state.copy()
                bad[row, 0] = bits
                bad.tofile(folder/'result.state.kv.key.bin')
                with self.assertRaisesRegex(ValueError, error):
                    verify(folder, folder/'previous')


if __name__ == '__main__':
    unittest.main()
