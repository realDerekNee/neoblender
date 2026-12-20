"""A failure on one frame, even below the printed precision, must withdraw the entire ratio."""

import unittest
from verify10 import status, failures, frames


def example():
    total = 1920 * 1080 * 3
    rows = []
    for i in sorted(frames):
        r = dict(
            scene="phone",
            frame=i,
            tag="constant",
            build="A",
            max_spp=256,
            minimum=16,
            sha256="neo",
            file_sha="neo",
            ref="target",
            target_sha="target",
            cycles="cy",
            sse=total,
            cy_sse=total,
            full=1.0,
            cy_full=1.0,
            frozen=2.0,
            cy_frozen=2.0,
            worst=2.1,
            cy_worst=2.2,
            tiles_pass=1000,
            tiles=1705,
            setup=0.1,
            trace=0.6,
            oidn=0.2,
            other=0.1,
            seconds=1.0,
            cy_seconds=5.0,
            deficits="",
        )
        for half in ("A", "B"):
            for k in ["psnr", "ssim", "detail"]:
                r[half + "_" + k] = r["floor_" + half + "_" + k] = 1.0
        rows.append(r)
    controls = {
        i: dict(sha256="cy", file_sha="cy", reference="target", target_sha="target", seconds=5.0)
        for i in frames
    }
    return rows, controls


class Gate(unittest.TestCase):
    def test_one_more_squared_code_value(self):
        rows, cy = example()
        self.assertEqual(status(rows, cy)["ratio"], 5)
        r = rows[-1]
        r.update(sse=r["cy_sse"] + 1, full=(1 + 1 / r["sse"]) ** 0.5, deficits="full")
        self.assertEqual(round(r["full"], 4), 1)
        self.assertEqual(status(rows, cy)["ratio"], "")
        r.update(deficits="")
        with self.assertRaises(AssertionError):
            status(rows, cy)

    def test_whole_preset_required(self):
        rows, cy = example()
        self.assertEqual(status(rows[1:], cy)["ratio"], "")
        with self.assertRaises(AssertionError):
            status([*rows, rows[0]], cy)
        for k, v in [
            ("tag", "other"),
            ("build", "b"),
            ("max_spp", 128),
            ("minimum", 8),
            ("cycles", "other"),
            ("sha256", "other"),
            ("target_sha", "other"),
            ("other", 0.2),
        ]:
            with self.subTest(k=k), self.assertRaises(AssertionError):
                status([dict(rows[0], **{k: v}), *rows[1:]], cy)

    def test_old_split_still_required(self):
        rows, cy = example()
        rows[-1]["A_detail"] = 0.99
        self.assertEqual(status(rows, cy)["ratio"], "")

    def test_per_frame_regions(self):
        rows, _ = example()
        r = rows[-1]
        r.update(
            scene="stage",
            strip=1.0,
            cy_strip=1.0,
            bias=-0.4,
            cy_bias=0.4,
            soft=0.3,
            cy_soft=0.3,
            left=-0.401,
            cy_left=-0.4,
        )
        self.assertEqual(failures(r), ["left"])
        r.update(scene="perfume", grain=1.00001, cy_grain=1.0, body=1.0, cy_body=1.0)
        self.assertEqual(failures(r), ["grain"])
        r.update(body=1.1, cy_worst=2.05, cy_frozen=1.99)
        self.assertEqual(failures(r), ["frozen", "worst", "body", "grain"])


if __name__ == "__main__":
    unittest.main()
