import unittest

from observation_cost import account


class Accounting(unittest.TestCase):
    def test_guides_and_completed_repairs(self):
        meta = dict(width=4, height=1, frames=3, temporal_observation_paths=6, temporal_guide_paths=2,
                    temporal_repair_paths=1, ms=19, timing=dict(trace_gpu_ms=15, trace_call_ms=14))
        rows, clocks = [], []
        for i, (kind, prefix, extra, guide, gpu) in enumerate([('key', 4, 2, 2, 9), ('repair', 0, 1, 0, 4),
                                                              ('hold', 0, 0, 0, 0)]):
            rows.append(dict(frame=i, kind=kind, prefix_paths=prefix, extra0=extra, extra1=0, extra2=0, extra3=0,
                             total=prefix + extra + guide, guide_paths=guide))
            if kind != 'hold':
                clocks.append(dict(frame=i, kind=kind, prefix_ms=prefix, tier0_ms=gpu-prefix, tier1_ms=0,
                                   tier2_ms=0, tier3_ms=0, tail_ms=0, gpu_ms=gpu, prefix_buffers=prefix,
                                   tier0_buffers=1, tier1_buffers=0, tier2_buffers=0, tier3_buffers=0))
        keys = [dict(frame=0, wavefront_plan='True', gpu_ms=9)]
        groups, shot = account('test', meta, rows, clocks, keys)
        self.assertEqual(shot['obs_gpu_ms_per_full_spp'], 6)
        self.assertEqual(shot['call_ms_per_full_spp'], 7)
        self.assertEqual(shot['other_gpu_ms'], 2)
        self.assertEqual(sum(g['paths'] for g in groups), 7)
        direct = [dict(rows[0], guide_paths=0, total=6), *rows[1:]]
        _, no_guide = account('direct', dict(meta, temporal_guide_paths=0), direct, clocks, keys)
        self.assertEqual(no_guide['other_gpu_ms'], 2)
        for invalid in [clocks[:-1], clocks*2, [dict(clocks[0], tier0_ms=1), clocks[1]]]:
            with self.assertRaises(ValueError):
                account('test', meta, rows, invalid, keys)
        with self.assertRaises(ValueError):
            account('test', dict(meta, timing=dict(trace_gpu_ms=12)), rows, clocks, keys)
