import unittest
from unittest.mock import patch
from pathlib import Path

from port_check import fixed_spatial, check
from profiles import PAIRS


class PortChecks(unittest.TestCase):
    def setUp(self):
        self.results = [dict(profile=p, case=k, passed='True', neo_clip_pct='0',
                             cycles_clip_pct='0', spatial_passed=str(k not in ('port2', 'port60')))
                        for p in ('physics', 'product') for k in PAIRS]

    def test_nonport_spatial_requires_product(self):
        self.assertTrue(fixed_spatial(self.results))
        for r in self.results:
            if r['profile'] == 'product' and r['case'] == 'area':
                r['spatial_passed'] = 'False'
        self.assertFalse(fixed_spatial(self.results))

    def test_incomplete_matrix(self):
        for rows in [self.results[:-1], self.results[:-1]+self.results[:1]]:
            with self.assertRaises(ValueError):
                fixed_spatial(rows)

    def test_product_must_converge_too(self):
        rec = dict(adapter='native-r6', profiles=['physics','product'], binary='probe',
                   ref='local', revision='12345678', dark=False)
        summary = [dict(profile=m, energy_passed='True', common='45', stress='6', passed='False')
                   for m in rec['profiles']]
        checks = [dict(run='product', check=k, passed='True') for k in
                  ('matched','millimeters1','millimeters2','clearChannel','negative','nonfinite')]
        data = {'summary.csv': summary, 'checks.csv': checks, 'cycles.csv': self.results}
        with patch('port_check.report'), patch('port_check.rows', side_effect=lambda p: data[p.name]), \
             patch('port_check.convergence', return_value=False) as high:
            self.assertFalse(check(Path('base'), rec, Path('high')))
            high.assert_called_once_with(Path('high'), rec, 16384)


if __name__ == '__main__':
    unittest.main()
