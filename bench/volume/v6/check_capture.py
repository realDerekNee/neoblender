"""Read the labelled packet, or an extracted directory. No Blender, Metal, or build tree."""

from hashlib import sha256
from pathlib import Path
from io import BytesIO
import sys
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from score import metrics
from verify_six import read, verify


def glass(d):
    # All centre windows are contained in 84x84, without reconstruction or display mapping.
    data = np.load(BytesIO((d / "glass.npz").read_bytes()), allow_pickle=False)
    count = 0
    for r in read(d, "linear"):
        name, version = r["scene"], r["version"]
        if name not in ("rose_feet", "perfume", "crescent") or version not in (
            "R5",
            "final",
            "final-fused",
        ):
            continue
        k = int(r["width"])
        a = (84 - k) // 2
        assert k in (12, 36, 84) and int(r["height"]) == k
        j = "RGB".index(r["channel"])

        def values(tag):
            x = data[name + "_" + tag]
            assert x.shape == ((8 if tag == "cycles" else 4), 84, 84, 3)
            return x[:, a : a + k, a : a + k, j].mean(axis=(1, 2), dtype=np.float64)

        u, v = values(version), values("cycles")
        stats = (
            u.mean(),
            v.mean(),
            100 * (u.mean() / v.mean() - 1),
            (u.var(ddof=1) / 4 + v.var(ddof=1) / 8) ** 0.5,
        )
        for value, key in zip(stats, ("native", "cycles", "bias_pct", "se")):
            np.testing.assert_allclose(value, float(r[key]), atol=1e-10, rtol=0)
        count += 1
    assert count == 63
    runs = []
    for r in read(d, "noise"):
        if r["scene"] != "crescent" or r["region"] != "fold":
            continue
        key = r["version"] + "_" + r["seeds"].replace("/", "_")
        pair = data[key].astype(np.float32)
        assert pair.shape == (2, 162, 142, 3)
        y = ((pair[0] - pair[1]) @ np.array([0.2126, 0.7152, 0.0722], np.float32)) / np.sqrt(2.0)
        high = (y - gaussian_filter(y, 0.94))[8:-8, 8:-8]
        value = np.sqrt(np.mean(high**2))
        np.testing.assert_allclose(value, float(r["high_rms"]), atol=2e-6, rtol=0)
        runs.append(key)
    assert {"R4-208_1789_8737", "R5-176_1789_8737", "final_1789_8737", "final_6131_23017"} <= set(runs)
    print(count, "linear checks and", len(runs), "independent-seed grain comparisons")


def study(d):
    p = d / "proof"
    if (d / "CHECKPOINT").is_file():
        from progress import verify_progress

        print("PARTIAL CHECKPOINT. No verdict on missing frames.")
        count = verify_progress(p)
        assert count < 39
    else:
        verify(p)
        count = 39
    glass(p)
    tests = read(p, "halves")
    full = read(p, "quality")
    first = read(p, "first-half")
    checked = 0
    for t in read(p, "timing"):
        n, i = t["scene"], int(t["frame"])
        folder = d / "frames" / f"{n}-{i:02d}"

        def records(rows):
            return [r for r in rows if r["scene"] == n and int(r["frame"]) == i]

        def read_rgb(file, digest=None):
            raw = (folder / file).read_bytes()
            if digest:
                assert sha256(raw).hexdigest() == digest
            with Image.open(BytesIO(raw)) as im:
                assert im.size == (1920, 1080)
                return np.array(im.convert("RGB"), dtype=np.float64) / 255.0

        def check(x, y, row, prefix=""):
            nonlocal checked
            m = metrics(x, y)
            for k in ("psnr", "ssim", "detail"):
                assert m[k] == float(row[prefix + k]), (n, i, k, m[k], row[prefix + k])
            checked += 1

        assert sha256((folder / "film.nb").read_bytes()).hexdigest() == t["source_sha"]
        assert sha256((folder / "reference.nb").read_bytes()).hexdigest() == t["reference_source_sha"]
        (q,) = records(full)
        (a,) = records(first)
        assert t["native_sha"] == a["native_sha"]
        candidate = read_rgb("native.png", t["native_sha"])
        check(candidate, read_rgb("2048.png", t["reference_sha"]), q)
        halves = {"A": read_rgb("A.png", a["reference_a_sha"]), "B": read_rgb("B.png")}
        for row in records(tests):
            target = row["target"]
            check(candidate, halves[target], row)
            check(halves["B" if target == "A" else "A"], halves[target], row, "other_")
        del halves, candidate
        print(n, i, checked, "image comparisons verified", flush=True)
    inputs = read(p, "inputs")
    assert checked == 5 * count
    for a in first:
        n, i = a["scene"], int(a["frame"])
        if any(t["scene"] == n and t["frame"] == a["frame"] for t in full):
            continue
        folder = d / "frames" / f"{n}-{i:02d}"
        (source,) = [q for q in inputs if q["scene"] == n and int(q["frame"]) == i]
        for file, k in [("film.nb", "native_source_sha"), ("reference.nb", "reference_source_sha")]:
            assert sha256((folder / file).read_bytes()).hexdigest() == source[k]
        assert not (folder / "2048.png").is_file() and not (folder / "B.png").is_file()
        check(read_rgb("native.png", a["native_sha"]), read_rgb("A.png", a["reference_a_sha"]), a)
    assert checked == 5 * count + 39 - count
    print("Verified", checked, "comparisons on all 39 positions")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run checks without Python optimization")
    location = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    if location.is_dir():
        study(location)
    else:
        with zipfile.ZipFile(location) as packet:
            study(zipfile.Path(packet))
