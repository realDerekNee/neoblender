"""Reject a partial retest or mixed physical models, including at the last frame."""
from pathlib import Path
import tempfile
import unittest

from references import digest, index, layout, required


class Controls(unittest.TestCase):
    def setUp(self):
        self.records = [
            dict(scene=s, spp=n, frame=i, revision='f'*40, sha256='0'*64,
                 path=layout(s, n, i), seed=42 if n == 64 else 79103 if s == 'p8' else 587,
                 denoiser='none' if n > 64 else 'oidn-quality-metal' if s == 'phone' else 'metal-nn')
            for s, n, i in required()
        ]

    def test_expected(self):
        self.assertEqual(len(index(self.records, 'f'*40)), 2*248 + 3 + 5)
        self.assertEqual(layout('phone', 512, 105), 'phone-ref/105.png')
        self.assertEqual(layout('phone', 512, 109), 'gt-512-phone/109.png')

    def test_missing_frame_or_duplicate(self):
        for pos in (0, 361, -1):
            partial = self.records.copy()
            partial.pop(pos)
            with self.assertRaises(ValueError):
                index(partial, 'f'*40)
        with self.assertRaises(ValueError):
            index(self.records + self.records[:1], 'f'*40)

    def test_wrong_source(self):
        for field, value in [('revision', 'a'*40), ('sha256', 'abc'), ('seed', 42),
                             ('path', 'old.png'), ('denoiser', 'metal-nn')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                index(self.records[:-1] + [dict(self.records[-1], **{field: value})], 'f'*40)

    def test_p8_frame_offsets_and_length(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'p8').mkdir()
            control = root/'p8/reference.rgba'
            control.write_bytes(bytes(17*128*192*4 - 1))
            with self.assertRaises(ValueError):
                digest(root, ('p8', 256, 0))
            with control.open('ab') as file:
                file.write(b'x')
            self.assertNotEqual(digest(root, ('p8', 256, 0)), digest(root, ('p8', 256, 16)))
