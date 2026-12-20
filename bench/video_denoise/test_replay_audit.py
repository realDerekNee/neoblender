"""Index, time and origin checks for isolated Cycles retries."""
import unittest

from replay_audit import audit


def sample(i, begin, end, overlap=False, start=None):
    start = i if start is None else start
    return dict(device=['Metal'], blender='5.3', frame=i, spp=96, seed=0, oidn=True, started=start,
                ended=start+0.75, seconds=0.75, encode_seconds=0.1 if i == begin else 0,
                render_overlap=[['1234', 'ffmpeg']] if overlap else [], encode_overlap=[],
                part=f'phone-{begin:03}-{end:03}.mp4')


class RejectBadReplay(unittest.TestCase):
    def setUp(self):
        self.original = [sample(0, 0, 0), sample(1, 1, 2, True), sample(2, 1, 2, True)]
        self.final = [sample(0, 0, 0), sample(1, 1, 1, start=3), sample(2, 2, 2, start=5)]

    def test_first_frame_kept_and_contaminated_part_fully_replaced(self):
        rows = audit('phone', self.original, self.final)
        self.assertEqual([r['replay'] for r in rows], [False, True, True])
        self.assertAlmostEqual(sum(r['isolated_s'] + r['encode_s'] for r in rows), 2.55)

    def test_changing_even_a_small_value_in_a_clean_row_is_rejected(self):
        self.final[0]['encode_seconds'] += 0.0001
        with self.assertRaisesRegex(ValueError, 'isolated measurement'):
            audit('phone', self.original, self.final)

    def test_relabelled_or_nonisolated_replay_is_rejected(self):
        for change in (dict(spp=80), dict(started=1, ended=1.75), dict(seconds=0.2),
                       dict(seed=5), dict(device=['CPU']), dict(encode_overlap=[['4', 'Blender']])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit('phone', self.original, self.final[:1] + [dict(self.final[1], **change)] + self.final[2:])

    def test_original_must_be_complete(self):
        with self.assertRaises(ValueError):
            audit('phone', self.original[:-1], self.final)
