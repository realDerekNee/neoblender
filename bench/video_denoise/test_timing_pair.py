import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import timing_pair


class MovieComparison(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.log = ''
        self.old = self.build('old', [14, 10, 12])
        self.new = self.build('new', [9, 10, 8])
        stream = patch.object(timing_pair, 'stream')
        stream.start()
        self.addCleanup(stream.stop)

    def build(self, name, times):
        rows = []
        root = self.root / name
        for i, sec in enumerate(times, 1):
            key = name + str(i)
            prefix = '2026-01-01 00:00:00 123 '
            self.log += prefix + 'locked job\n' + prefix + key + ' wall ' + str(sec) + ' exit 0 overlap []\n'
            self.log += prefix + 'release job held 15\n'
            trial = root / 'trials' / key
            trial.mkdir(parents=True)
            video = trial / 'fast-rgb.mp4'
            video.write_bytes(key.encode())
            d = dict(gpu=True, cpu_frames=0, single_frame_gpu_frames=0, width=1920, height=1080,
                     frames=25, temporal_interiors=0, temporal_motion_frames=25, requested_spp=64,
                     denoiser='metal-nn', temporal_observation_paths=51840000, temporal_guide_paths=0,
                     temporal_repair_paths=0, ms=sec*1000)
            source = trial / 'fast.json'
            source.write_text(json.dumps(dict(artifacts=[dict(details=d, bytes=len(key))])))
            chosen = sec == sorted(times)[1]
            if chosen:
                for path in (source, video):
                    (root / path.name).write_bytes(path.read_bytes())
            rows.append(dict(scene='fast', run=i, record=key, seconds=sec, spp=1, chosen_median=chosen,
                             binary_sha256='f'*64, sha256=timing_pair.digest(video)))
        with (root / 'trials/fast-times.csv').open('w') as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
        return root

    def compare(self):
        return timing_pair.pair('fast', self.old, self.new, self.log)

    def test_uses_both_medians(self):
        self.assertEqual(self.compare()['runtime_change_pct'], -25.0)

    def test_unselected_movie_must_match_too(self):
        (self.old / 'trials/old1/fast-rgb.mp4').write_bytes(b'fake')
        with self.assertRaises(ValueError):
            self.compare()

    def test_wrong_master_fails(self):
        (self.new / 'fast-rgb.mp4').write_bytes(b'new3')
        with self.assertRaises(ValueError):
            self.compare()

    def test_cross_version_settings(self):
        for p in self.new.rglob('fast.json'):
            p.write_text(p.read_text().replace('"requested_spp": 64', '"requested_spp": 32'))
        with self.assertRaises(ValueError):
            self.compare()
