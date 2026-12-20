"""Separate pre-encode and decoded errors on the exact same R6 observations.

The evidence includes only five uncompressed source frames per arm. The selection
was made in run14 and deliver14 before either finished movie was observed. No
access to the reference or the ROIs is required by the renderer.
"""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
from math import log10
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter
from compare_dev import unpack
from score14 import delivery, keys, g, p, r, read, references

samples = (16, 60, 103, 201, 229)


def rgb(data, expected):
    with Image.open(BytesIO(data)) as image:
        assert image.mode == "RGBA" and image.size == (1920, 1080)
        assert sha256(image.tobytes()).hexdigest() == expected
        return np.asarray(image.convert("RGB"))


def archive(k, verify):
    path = p / (k + "-inputs.zip")
    output = {}
    create = not path.is_file()
    assert not (create and verify)
    # Do not leave a half-written archive on an interrupted diagnostic.
    pending = path.with_suffix(".zip.partial")
    with ZipFile(pending if create else path, "w" if create else "r") as z:
        for name, tag in (("base", k + "-64"), ("new", k)):
            a, _ = delivery(k, tag)
            frames = [frame for group in a["groups"] for frame in group["frames"]]
            for i in samples:
                key = f"{tag}/{i:03}.png"
                if create:
                    z.writestr(key, (r / key).read_bytes())
                output[i, name] = rgb(z.read(key), frames[i]["sha"])
        assert len(z.infolist()) == 10
    if create:
        pending.rename(path)
    return output


def analyze(k, verify):
    raw = archive(k, verify)
    truth = references(k, True)
    crops = {
        row["reason"]: row["crop"]
        for row in read(k + "-review")["stills"]
        if row["reason"] in ("metal", "eye")
    }
    output = []
    for i in samples:
        ref = truth[i].astype("f")
        y = g.assess6.luma(ref)
        spread = maximum_filter(y, 3) - minimum_filter(y, 3)
        dy, dx = np.gradient(y)
        features = np.hypot(dy, dx) > 12
        areas = dict(
            full=np.s_[:, :],
            center=g.box,
            low=spread <= 2,
            medium=(spread > 2) & (spread <= 12),
            high=spread > 12,
        )
        if k == "attic" and i == 201:
            assert len(crops) == 2
            for reason, (x0, y0, x1, y1) in crops.items():
                areas[reason] = np.s_[y0:y1, x0:x1]
        for name, tag in (("base", k + "-64"), ("new", k)):
            movie = unpack(p / (tag + ".mp4"), i)
            for step, image in (("input", raw[i, name]), ("decoded", movie)):
                errors = g.assess6.luma(image.astype("f")) - y
                grad = np.hypot(*np.gradient(errors))
                squared = np.square(image - ref).sum(axis=2, dtype="f8")
                for area, mask in areas.items():
                    err = abs(errors[mask])
                    mse = squared[mask].mean() / 3
                    strong = features[mask]
                    output.append(
                        dict(
                            frame=i,
                            arm=name,
                            version=step,
                            region=area,
                            pixels=err.size,
                            mae=float(err.mean(dtype="f8")),
                            sse=int(squared[mask].sum()),
                            psnr=10 * log10(255**2 / mse) if mse else "",
                            strong=int(strong.sum()),
                            edge_mae=float(err[strong].mean(dtype="f8")) if strong.any() else "",
                            gradient_error=float(grad[mask][strong].mean(dtype="f8"))
                            if strong.any()
                            else "",
                        )
                    )
    g.store(k + "-stages.csv", output, verify)
    # Spot checks against independent full-film FFmpeg decode. The per-region
    # gradient error above uses the original full-frame image at crop edges.
    for item in g.table(p / (k + "-frames.csv")):
        if int(item["frame"]) not in samples:
            continue
        (decoded,) = [
            v
            for v in output
            if v["arm"] == item["method"]
            and v["frame"] == int(item["frame"])
            and v["version"] == "decoded"
            and v["region"] == "full"
        ]
        assert abs(float(item["psnr"]) - decoded["psnr"]) < 1e-4
    for roi, ids in [("center", (16, 103, 229))] + [(a, (201,)) for a in crops]:
        for step in ("input", "decoded"):
            base, new = [
                np.mean(
                    [
                        row["mae"]
                        for row in output
                        if row["region"] == roi
                        and row["version"] == step
                        and row["frame"] in ids
                        and row["arm"] == arm
                    ]
                )
                for arm in ("base", "new")
            ]
            print(k, roi, step, f"{base:.6f} -> {new:.6f} ({new - base:+.6f})")


if __name__ == "__main__":
    for k in [x for x in sys.argv[1:] if x in keys] or keys:
        analyze(k, "--verify" in sys.argv)
