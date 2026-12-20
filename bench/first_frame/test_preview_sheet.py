import struct
import unittest

from preview_sheet import split_image, stack


class PreviewSheet(unittest.TestCase):
    def test_packed_pages_obey_pitch_and_short_last_page(self):
        def page(i, n=16):
            return dict(page=i, rows=[None]*n)
        order = [page(0), page(1), page(2), page(3, 5)]
        batches = list(stack(order, [96, 144, 96, 144]))
        self.assertEqual([[p["page"] for p in b] for b in batches], [[0, 2], [1, 3]])
        self.assertEqual(len(order), 4)
        self.assertEqual(len(list(stack(order[:2], [96, 144]))), 2)

    def test_origins_padding_and_header(self):
        for origin in (0, 32):
            header = bytearray(18)
            header[0], header[2], header[16], header[17] = 2, 2, 24, origin
            struct.pack_into("<2H", header, 12, 8, 12)
            data = [bytes([i+1])*24 for i in range(12)]
            src = header + b"ID" + b"".join(data[::-1] if origin else data)
            first, last = split_image(src, 2, 22)
            self.assertEqual(first[18:], b"".join(data[:8]))
            self.assertEqual(last[18:], b"".join(data[8:])+bytes(4*24))
            self.assertEqual(struct.unpack_from("<2H", last, 12), (8, 8))
            self.assertEqual((last[0], last[17]), (0, 0))
            for image, size, count in [(src, 2, 32), (src[:-1], 2, 22), (src, 3, 22)]:
                with self.assertRaises(ValueError):
                    list(split_image(image, size, count))
