import csv
import tempfile
import unittest
from pathlib import Path

from blind import LIMITS
from holdout_report import write_tables


class HoldoutReportTests(unittest.TestCase):
    def test_signed_bias_gaps_and_control_failures(self):
        p = dict(families=['indirect'], limits=LIMITS)
        pack = dict(seeds=[55])
        row = dict(frame=0, trial=0,
                   neo=dict(energy=-.03, nrmse=.03, clipped=.042,
                            failed=['energy', 'excess', 'clip_gap'], seconds=[2, 4, 1]),
                   cycles=dict(isolated=2, nrmse=.02, clipped=.01, failed=['isolated'], seconds=[1, 3, 2]))
        with tempfile.TemporaryDirectory(dir='.audit') as tmp:
            dest = Path(tmp)
            write_tables(dest, p, pack, dict(candidate=dict(revision='abc', rows=[row])))
            with (dest/'frames.csv').open() as f:
                samples = list(csv.DictReader(f))
            with (dest/'failures.csv').open() as f:
                bad = list(csv.DictReader(f))
        self.assertEqual([r['engine'] for r in samples], ['neo', 'cycles'])
        self.assertEqual([r['median_s'] for r in samples], ['2', '2'])
        self.assertEqual([r['gate'] for r in bad], ['energy', 'excess', 'clip_gap', 'isolated'])
        for r, v in zip(bad, [-.03, .01, .032, 2]):
            self.assertEqual((r['frame'], r['trial'], r['seed']), ('f00', '0', '55'))
            self.assertAlmostEqual(float(r['value']), v)
            self.assertEqual(float(r['limit']), LIMITS[r['gate']])
        self.assertEqual((bad[-1]['engine'], bad[-1]['unit']), ('cycles', 'pixels'))

    def test_smoke_records_stay_untimed(self):
        m = dict(failed=[], seconds=[])
        s = dict(frame=0, trial=0, neo=m, cycles=m)
        with tempfile.TemporaryDirectory(dir='.audit') as tmp:
            d = Path(tmp)
            write_tables(d, dict(families=['indirect'], limits=LIMITS), dict(seeds=[1]),
                         dict(candidate=dict(revision='abc', rows=[s])))
            with (d/'failures.csv').open() as f:
                self.assertFalse(list(csv.DictReader(f)))
            with (d/'frames.csv').open() as f:
                self.assertEqual([r['median_s'] for r in csv.DictReader(f)], ['', ''])
