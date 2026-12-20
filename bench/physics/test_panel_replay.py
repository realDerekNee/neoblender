import unittest
import numpy as np

from panel_replay import compare, validate


class Panels(unittest.TestCase):
    def test_binding(self):
        record = dict(binary='abc', draw='receipt', revision='1'*40, probe_sha256='2'*64)
        validate(record, 'receipt')
        for key, value in [('binary','../abc'), ('binary','cycles'), ('draw','other'),
                           ('revision','1'*7), ('probe_sha256','')]:
            with self.assertRaises(ValueError):
                validate(dict(record, **{key:value}), 'receipt')

    def test_one_noisy_seed_and_one_clamped_seed(self):
        ref = np.ones((16,16,3))
        images = {('reference','cycles',f'f02_{i}'):ref for i in range(2)}
        for engine in ['cycles','neo']:
            for group in ['target','off']:
                for i in range(3):
                    images[group,engine,f'f02_{i}'] = ref.copy()
        for group in ['target','off']:
            x = images[group,'neo','f02_1']
            x[::2] += .006
            x[1::2] -= .006
        images['off','neo','f02_2'] *= 1.02
        rows = compare(images, [23,42,91])
        self.assertEqual([r['neo']['failed'] for r in rows], [[], ['excess'], ['clip_gap']])
        self.assertAlmostEqual(rows[1]['neo']['energy'], 0.)
        self.assertAlmostEqual(rows[1]['excess'], .006)
        self.assertEqual(rows[2]['seed'], 91)

    def test_incomplete_pair_rejected(self):
        ref = np.ones((16,16,3))
        images = {('reference','cycles',f'f02_{i}'):ref for i in range(2)}
        with self.assertRaises(KeyError):
            compare(images, [1,2,3])
