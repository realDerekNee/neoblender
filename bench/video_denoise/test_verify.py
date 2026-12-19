"""CPU-only regression tests for the audit counterexample and each individual veto."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from verify import check


class Verification(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir='target' if Path('target').is_dir() else '.')
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.details = dict(gpu=True, cpu_frames=0, single_frame_gpu_frames=0, frames=25,
                            width=1920, height=1080, requested_spp=64, temporal_keys=25,
                            temporal_interiors=0, static_reuse_frames=0, temporal_motion_frames=25,
                            temporal_min_history_pixels=2000000, temporal_history_pixels=50000000, ms=1000)
        self.rows = [dict(frame=i, still_db=40, video_db=40, delta_db=0,
                          still_crop_db=40, video_crop_db=40, crop_delta_db=0,
                          moving_pixels=100 if i else 0, video_moving_mae=1 if i else None,
                          still_moving_mae=1 if i else None, video_temporal_rmse=1 if i else None,
                          still_temporal_rmse=1 if i else None) for i in range(25)]

    def verify(self, name='fast'):
        (self.root / (name+'.json')).write_text(json.dumps(dict(artifacts=[dict(details=self.details)])))
        with (self.root / (name+'-parity.csv')).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.rows[0])
            writer.writeheader()
            writer.writerows(self.rows)
        return check(name, 25, 2, self.root)

    def test_equal(self):
        self.assertTrue(self.verify()['passed'])

    def test_p8_counterexample(self):
        self.details.update(temporal_min_history_pixels=1, temporal_history_pixels=25)
        self.rows = [dict(frame=i, delta_db=0, crop_delta_db=-10, video_temporal_rmse=10,
                          still_temporal_rmse=1) for i in range(25)]
        self.assertFalse(self.verify()['passed'])

    def test_each_veto(self):
        for field, changes in [('crop_ok', dict(video_crop_db=30, crop_delta_db=-10)),
                               ('temporal_ok', dict(video_temporal_rmse=10)),
                               ('motion_ok', dict(video_moving_mae=1.00001)),
                               ('full_ok', dict(video_db=39.99, delta_db=-.01)),
                               ('full_ok', dict(video_db=39.99, delta_db=2)),
                               ('motion_ok', dict(moving_pixels=0, video_moving_mae=None)),
                               ('motion_ok', dict(video_moving_mae=float('nan'))),
                               ('temporal_ok', dict(still_temporal_rmse=None)),
                               ('crop_ok', dict(crop_delta_db=float('inf')))]:
            with self.subTest(field=field, changes=changes):
                prev = self.rows[-1]
                self.rows[-1] = dict(prev, **changes)
                result = self.verify()
                self.assertFalse(result['passed'])
                self.assertFalse(result[field])
                self.rows[-1] = prev

    def test_history_and_fallback(self):
        normal = self.details.copy()
        for changes in [dict(temporal_min_history_pixels=1, temporal_history_pixels=25),
                        dict(single_frame_gpu_frames=1), dict(cpu_frames=1), dict(ms=2001)]:
            self.details = dict(normal, **changes)
            result = self.verify()
            self.assertFalse(result['passed'])
            self.assertEqual(result['fallback_fraction'], (self.details['cpu_frames']+
                                                          self.details['single_frame_gpu_frames']) / 25)

    def test_sweep(self):
        for loss in (False, True):
            with (self.root/'sweep-512.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['frame','stage','psnr_db','band_db'])
                for i in range(105,110):
                    writer.writerow([i,'still',40,35])
                    writer.writerow([i,'temporal',41,34 if i == 107 and loss else 35])
            self.assertEqual(self.verify('phone')['passed'], not loss)


if __name__ == '__main__':
    unittest.main()
