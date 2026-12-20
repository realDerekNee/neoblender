"""Audit the delivered PNGs independently. Needs NumPy, SciPy and Pillow, no renderer or GPU.

python check_pixels.py [path-to-NeoBlender-Volume-R10]
"""

from pathlib import Path
import csv, hashlib, sys, json, math
from collections import Counter
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image

L = np.array([0.2126, 0.7152, 0.0722])
shots = ("phone", "perfume", "stage")
positions = {1, 6, 11, 16, 21, 26, 31, 36, 41, 46, 51, 56, 60}


def read_png(file, sha):
    assert hashlib.sha256(file.read_bytes()).hexdigest() == sha, str(file)
    with Image.open(file) as image:
        assert image.size == (1920, 1080)
        return np.asarray(image.convert("RGB")).astype(np.int32)


def sqsum(diff):
    # Different implementation from the scoring driver. Running row sums,
    # then vertical sums, with no integral-image corner subtraction.
    d = np.sum(diff * diff, axis=2, dtype=np.int64)
    x = np.unique(np.r_[np.arange(0, 1712, 32), 1712])
    y = np.unique(np.r_[np.arange(0, 936, 32), 936])
    across = np.pad(np.cumsum(d, axis=1), ((0, 0), (1, 0)))
    down = np.pad(np.cumsum(across[:, x + 208] - across[:, x], axis=0), ((1, 0), (0, 0)))
    return int(d.sum()), down[y + 144] - down[y], x, y


def field(diff, x, y, w=208, h=144):
    return diff[y : y + h, x : x + w]


def rms(d):
    return np.mean(np.square(d, dtype=np.float64)) ** 0.5


def verify_images(root):
    with (root / "proof/matched.csv").open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 39 and {(r["scene"], int(r["frame"])) for r in data} == {
        (s, i) for s in shots for i in positions
    }
    with (root / "proof/blind.json").open() as f:
        ticket = json.load(f)
    blind = root / "blind-200.png"
    assert hashlib.sha256(blind.read_bytes()).hexdigest() == ticket["plate"]
    with Image.open(blind) as image:
        assert image.size == (2608, 1576) and image.mode == "RGB" and not image.info
        target = np.asarray(image)
    canvas = np.full_like(target, 24)
    result = Counter()
    assert [p["scene"] for p in ticket["layout"]] == list(shots)
    for row in data:
        n, i = row["scene"], int(row["frame"])

        def check(k, num):
            assert math.isclose(float(row[k]), num, abs_tol=1.0e-10, rel_tol=1.0e-10), (n, i, k, num, row[k])

        def frame(engine, code):
            return read_png(root / "1080p" / n / engine / f"{i:02d}.png", row[code])

        reference = frame("2048", "ref")
        pair = [frame("Neo", "sha256"), frame("Cycles", "cycles")]
        scores = []
        for prefix, a in zip(["", "cy_"], pair):
            d = a - reference
            total, tiles, x, y = sqsum(d)
            assert int(row[prefix + "sse"]) == total
            check(prefix + "full", (total / d.size) ** 0.5)
            scores.append(tiles)
            for key in ("worst", "their", "frozen"):
                X, Y = int(row[key + "_x"]), int(row[key + "_y"])
                assert X in x and Y in y
                check(prefix + key, rms(field(d, X, Y)))
                if (key, prefix) in [("worst", ""), ("their", "cy_")]:
                    Y0, X0 = np.unravel_index(np.argmax(tiles), tiles.shape)
                    assert (X, Y) == (x[X0], y[Y0])
            if n == "perfume":
                patch = field(d, 720, 690, 244, 124)
                check(prefix + "body", rms(patch))
                lum = patch @ L
                check(prefix + "grain", rms(lum - gaussian_filter(lum, 1.1)))
                if i == 56:
                    check(prefix + "line_error", rms(field(d, 1182, 360, 3, 90)))
                    check(prefix + "line", np.mean(field(a, 1183, 360, 1, 90) @ L))
            if n == "stage" and i == 60:
                patch = field(d, 64, 640)
                check(prefix + "strip", rms(patch))
                check(prefix + "left", np.mean(patch[:72, :16] @ L))
                check(prefix + "bias", np.mean(patch @ L))
                check(prefix + "soft", rms(gaussian_filter(patch @ L, 4)))
        assert int(row["tiles_pass"]) == np.sum(scores[0] <= scores[1])
        assert scores[0].size == int(row["tiles"])
        result[n] += int(int(row["sse"]) <= int(row["cy_sse"]))
        j = shots.index(n)
        layout = ticket["layout"][j]
        if layout["frame"] == i:
            assert layout["hashes"] == [row["sha256"], row["cycles"]]
            assert layout["first"] in [0, 1]
            weak = min(
                (v for v in data if v["scene"] == n),
                key=lambda v: (float(v["margin_detail"]), int(v["frame"])),
            )
            assert row == weak
            for s in range(2):
                x0, y0 = 1320 * s, 532 * j
                for X, Y, w, h in layout["windows"]:
                    roi = field(pair[s ^ layout["first"]], X, Y, w, h)
                    canvas[y0 : y0 + h * 2, x0 : x0 + w * 2] = np.kron(roi, np.ones((2, 2, 1), dtype="u1"))
                    x0 += w * 2 + 8
    assert np.array_equal(canvas, target)
    print("Verified 117 file hashes, 39 frame pairs, 1705 matched windows per frame, and all blind pixels.")
    print("Full-frame only:", dict(result))


if __name__ == "__main__":
    assert __debug__
    verify_images(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
