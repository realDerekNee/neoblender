"""Small CPU regression tests for the R19 command ledger."""
import unittest,copy,json
from pathlib import Path
from dispatch19 import audit_dispatch

def read(f):
    return json.loads((Path(__file__).resolve().parent/'evidence'/f).read_text())

class Dispatch(unittest.TestCase):
    def setUp(self):
        self.t=read('scanBanded/post2/result.json')['result']['trace']
    def test_real_segments(self):
        times=audit_dispatch(self.t)
        self.assertEqual([t['submissions'] for t in times],[452,442,459])
        self.assertLess(abs(times[1]['longest']-92.5872),0.001)
    def test_missing_tail(self):
        self.t['wave_rows'][-1]-=1
        with self.assertRaises(AssertionError):audit_dispatch(self.t)
    def test_rounding_slack_does_not_hide_command(self):
        self.t['submission_ms'].pop()
        with self.assertRaises(AssertionError):audit_dispatch(self.t)
    def test_impossible_clock(self):
        self.t['submission_ms'][12]=float('nan')
        with self.assertRaises(AssertionError):audit_dispatch(self.t)
    def test_deferred_non_wave(self):
        a=read('springOrder/post5/result.json')['result']['trace']
        self.assertEqual([t['submissions'] for t in audit_dispatch(a)],[468]*3)
        b=read('springOrder/post6/result.json')['result']['trace']
        self.assertEqual([t['submissions'] for t in audit_dispatch(b)],[6]*3)
    def test_device_incomplete(self):
        self.t['wave_bands_per_group'].pop()
        with self.assertRaises(AssertionError):audit_dispatch(self.t)
if __name__=='__main__':unittest.main()
