"""Track the projected ball centres, their contact points and two virtual images."""

import math
import numpy as np
from PIL import Image, ImageDraw
from measure import film, frameset, movie, csvout, reference, psnr, luma, mean, out
from review3 import banner, encoder, zoom, header
from compare import label, TEAL, GOLD


def footprints(i):
    t = i / 239
    a = 2 * math.pi * t
    eye = np.array([0.0, -4.9, 1.26]) + (t - 0.5) * np.array([0.74, 0.26, -0.12])

    def unit(d):
        return d / np.linalg.norm(d)

    fwd = unit(np.array([0, 0.48, 0.45]) - eye)
    right = unit(np.cross(fwd, [0, 0, 1]))
    up = np.cross(right, fwd)

    def project(x, y, z, r):
        v = np.array([x, y, z]) - eye
        q = 1920 * (48 / 36) / np.dot(fwd, v)
        return round(960 + q * np.dot(right, v)), round(540 - q * np.dot(up, v)), math.ceil(r * q)

    for key, x, y, r in [
        ("red", -1.06 * math.cos(a), -0.06 + 0.2 * math.sin(a), 0.174),
        ("teal", 0.85 * math.cos(a + 0.48), 0.67 + 0.13 * math.sin(2 * a), 0.132),
    ]:
        yield (
            key,
            dict(
                body=project(x, y, r, r),
                foot=project(x, y, 0, r),
                floor=project(x, y, -r, r),
                window=project(x, 2 * 2.74 - y, r, r),
            ),
        )


def score(i, key, regions, method, delta):
    for region, (x, y, r) in regions.items():
        h = math.ceil(0.23 * r) if region == "foot" else r + 6
        w = math.ceil(1.4 * r) if region == "foot" else r + 6
        left = max(0, x - w)
        top = max(0, y - h)
        e = delta[top : y + h, left : x + w]
        assert e.size
        yield dict(
            frame=i,
            group="main" if i in frameset("classroom") or i - 1 in frameset("classroom") else "extra",
            ball=key,
            region=region,
            method=method,
            x=left,
            y=top,
            w=e.shape[1],
            h=e.shape[0],
            mae=mean(abs(luma(e))),
            psnr=psnr(e),
        )


def review():
    rows = []
    ids = {i + j for i in frameset("duo") for j in [0, 1]}
    p = encoder("duo-contact")
    methods = ["base", "duo-check"]
    try:
        for i, arr in enumerate(zip(*(film(movie("duo", k)) for k in methods), strict=True)):
            page = banner(i, "duo", 1920, 1080, "跟随接触点    /    地面反射与遮挡")
            if i in ids:
                ref = reference("duo", i)
            for j, (method, im) in enumerate(zip(methods, arr, strict=True)):
                img = Image.fromarray(im)
                if i in ids:
                    diff = im.astype("f") - ref
                for b, (key, regions) in enumerate(footprints(i)):
                    if i in ids:
                        rows.extend(score(i, key, regions, method, diff))
                    cx, cy, _ = regions["foot"]
                    x = 24 + (2 * b + j) * 472
                    s = 2 if b == 0 else 3
                    w, h = 456 // s, 852 // s
                    y = min(1080 - h, cy - h // 2)
                    title = ["红球", "青球"][b] + "    /    " + ["原版 64 spp", "本轮"][j]
                    color = [GOLD, TEAL][j]
                    header(page, x, title, color)
                    label(ImageDraw.Draw(page), (x + 456, 98), f"{s}×", 21, color, mono=True, right=True)
                    page.paste(zoom(img, cx - w // 2, y, w, h, s), (x, 134))
            p.stdin.write(page.tobytes())
    finally:
        p.stdin.close()
        assert p.wait() == 0
    assert len(rows) == 320 and i == 239
    csvout(out / "duo-actors.csv", rows)
    for key in ["red", "teal"]:
        for region in ["body", "foot", "floor", "window"]:
            print(
                key,
                region,
                [
                    round(
                        mean(
                            [
                                r["mae"]
                                for r in rows
                                if r["ball"] == key and r["region"] == region and r["method"] == method
                            ]
                        ),
                        4,
                    )
                    for method in methods
                ],
            )


if __name__ == "__main__":
    review()
