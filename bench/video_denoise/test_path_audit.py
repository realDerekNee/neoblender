import unittest

import path_audit


class SampleLog(unittest.TestCase):
    key = ('NB_VIDEO_PLAN frame=0 width=3 height=1 tile=2 prefix=3 guide=4 '
           'limits=[11, 6, 4, 3] counts=[1, 1, 0, 0] tiles=[[1, 0, 0, 0], [0, 1, 0, 0]]')
    repair = ('NB_VIDEO_PLAN frame=1 width=3 height=1 tile=2 prefix=0 guide=0 '
              'limits=[4, 2, 1, 1] counts=[0, 0, 1, 0] tiles=[[0, 0, 1, 0], [0, 0, 0, 0]]')
    meta = dict(width=3, height=1, frames=3, static_reuse_frames=1, temporal_keys=1,
                temporal_interiors=1, temporal_focus_pixels=2, temporal_repaired_pixels=1,
                temporal_observation_paths=20, temporal_guide_paths=4, temporal_repair_paths=1)

    def test_interleaved_plans_and_hold(self):
        frames, cells = path_audit.reconcile(path_audit.parse([self.repair, 'debug', self.key]), self.meta)
        self.assertEqual([f[-2] for f in frames], [24, 1, 0])
        self.assertEqual([len(f) for f in frames], [18]*3)
        self.assertEqual(cells[1], [0, 2, 0, 1, 0, 1, 0, 0, 0, 3, 0, 0])

    def test_compact_observation_accounts_for_the_guide_once(self):
        key = self.key.replace('prefix=3', 'prefix=0')
        meta = dict(self.meta, temporal_observation_paths=17)
        plans = path_audit.parse([key, self.repair])
        frames, cells = path_audit.reconcile(plans, meta)
        self.assertEqual([row[1] for row in frames], ['key', 'repair', 'hold'])
        self.assertEqual([row[-2] for row in frames], [21, 1, 0])
        self.assertEqual(sum(sum(cell[8:]) for cell in cells), 18)
        with self.assertRaises(ValueError):
            path_audit.reconcile(plans, self.meta)

    def test_duplicate_and_bad_counts(self):
        for lines in ([self.key]*2, [self.key[:-3]], [self.key.replace('counts=[1', 'counts=[2')],
                      [self.key.replace('1, 1, 0, 0', '1, 2, 0, 0').replace('0, 1, 0, 0', '0, 2, 0, 0')]):
            with self.assertRaises(ValueError):
                path_audit.parse(lines)

    def test_missing_or_disagreeing_dispatch(self):
        with self.assertRaises(ValueError):
            path_audit.reconcile(path_audit.parse([self.key]), self.meta)
        for key in self.meta:
            with self.assertRaises(ValueError, msg=key):
                path_audit.reconcile(path_audit.parse([self.key, self.repair]), dict(self.meta, **{key: self.meta[key]+1}))
