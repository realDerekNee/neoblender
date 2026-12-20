import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from supplement import supplemental_score, validate


class Supplement(unittest.TestCase):
    def setUp(self):
        self.p = dict(tier='full', candidates={'original':'0'*40}, profile='product',
                      families=['motion-0', 'motion-1'], budget=dict(trials=1, repeats=3))
        self.reg = dict(ref='late', revision='1'*40, draw='receipt')
        self.builds = {'late':dict(binary='probe', revision='1'*40, probe_sha256='2'*64)}

    def test_binding(self):
        self.assertEqual(validate(self.p, 'receipt', self.reg, self.builds), 'late')
        for field, bad in [('revision', '3'*40), ('ref', 'original'), ('draw', 'older')]:
            with self.assertRaises(ValueError):
                validate(self.p, 'receipt', dict(self.reg, **{field: bad}), self.builds)
        for name in ('../cycles', 'cycles'):
            with self.assertRaises(ValueError):
                validate(self.p, 'receipt', self.reg, {'late':dict(self.builds['late'], binary=name)})

    def test_no_post_draw_speedup_even_with_perfect_frames(self):
        frames = ['f00', 'f01']
        def pair(src, extra, p, pack, builds, frame, platform):
            self.assertEqual(p['candidates'], {'late':'1'*40})
            images, times = {}, {}
            for i in range(2):
                images['reference','cycles',frame+'_'+str(i)] = np.ones((8,8,3))
            for who in ('cycles','late'):
                for group in ('target','off'):
                    images[group,who,frame+'_0'] = np.ones((8,8,3))
                times['target',who,frame+'_0'] = [1.,2.,3.]
            return images, times, ('test',('metal',))
        with patch('supplement.verify', return_value=(self.p, dict(frames=frames))), \
                patch('supplement.load', side_effect=[self.builds, self.reg]), \
                patch('supplement.paired_frame', side_effect=pair):
            _, _, result = supplemental_score(Path('formal'), Path('extra'), 'receipt')
        r = result['late']
        self.assertTrue(r['quality_passed'])
        self.assertFalse(r['eligible'])
        self.assertIsNone(r['speedup'])
        self.assertEqual(r['rows'][1]['neo']['temporal'], 0.)
        self.assertNotIn('late', self.p['candidates'])
