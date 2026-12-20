"""Review product regions at 2:1 using one AgX presentation per matched seed."""

import sys
from pathlib import Path

import numpy as np
from physics_r2_report import FG, MINT, SOFT, canvas, read
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
from trace_detail_gate import cameras
from trace_panels164 import display
from trace_reference168 import covered, signed
from trace_score161 import load, pm, q, save
from trace_suite164 import glass, read_film

REGIONS = {
    "left": (505, 304, 550, 475),
    "center": (550, 304, 710, 475),
    "right": (710, 304, 775, 475),
    "dark": (619, 393, 678, 462),
    "cap": (505, 232, 775, 304),
    "reflection": (495, 525, 785, 720),
}


def detail(img, ref):
    result = []
    for k, (x, y, r, b) in REGIONS.items():
        rgb = np.asarray(img, dtype=np.float64)[y:b, x:r]
        diff = rgb - np.asarray(ref, dtype=np.float64)[y:b, x:r]
        weights = np.array([0.2126, 0.7152, 0.0722])
        luma = rgb @ weights
        high = luma - gaussian_filter(luma, 1.1)
        result.append(
            {
                "region": k,
                "mae": np.abs(diff).mean(),
                "off24": int((np.max(np.abs(diff), axis=2) > 24).sum()),
                "peaks": int(
                    np.sum((high >= 45) & (high == maximum_filter(high, size=3)))
                ),
                "bright": int((luma >= 200).sum()),
                "hp_std": high.std(),
                "residual_low_std": gaussian_filter(diff @ weights, 4).std(),
            }
        )
    return result


def signed_archive(root):
    d = root / "round162"
    old = load(d / "common.json")
    a = load(root.parent / "integrated/r11/references/perfume_glass/receipt.json")
    alt = root.parent / "integrated/r11/references/perfume_glass/common.npy"
    assert old["linear"] == pm.digest(d / "common.npy")
    assert a["linear"] == pm.digest(alt)
    product = q.load(alt)
    bad = q.load(d / "common.npy")
    control = cameras(root)
    assert all(not q.valid_energy(q.score(image, bad)) for image in control.values())
    return q.score(bad, product)["noise_pct"]


def main(root):
    d = root / "round162"
    score = signed_archive(root)
    print("old eq6 vs other product reference", score)
    reference = signed(root) if covered(root) else None
    rows = read(d / "cases.csv")
    controls = cameras(root)
    summary = []
    for i, seed in enumerate(glass.SEEDS):
        other = glass.SEEDS[(i + 1) % len(glass.SEEDS)]
        ref = reference if reference is not None else controls[other]
        first = (
            "Cycles 8192" if reference is not None else f"Cycles 128 · 另一颗 {other}"
        )
        images = [display(ref, seed, True), display(controls[seed], seed, True)]
        picks = sorted(
            [x for x in rows if x["scene"] == glass.SCENE and int(x["pair"]) == i],
            key=lambda x: x["arm"],
        )
        for p in picks:
            assert int(p["seed"]) == seed
            images.append(display(read_film(p["file"], ref.shape), seed, True))
        out, _, txt = canvas(2492, 1172)
        txt(22, 40, f"香水    /    严格档    ·    {seed}", 32, FG, True)
        txt(
            2465,
            40,
            "同一 AgX 转换    ·    200% 最近邻    ·    对照原始像素",
            24,
            MINT,
            False,
            "rm",
        )
        for j, (img, label) in enumerate(
            zip(
                images,
                [first, f"Cycles 128 · {seed}", "A   /   关闭", "B   /   四维与半球"],
                strict=True,
            )
        ):
            left = 22 + 618 * j
            txt(left, 101, label, 24, SOFT, True)
            crop = img.crop((490, 224, 790, 720))
            pix = crop.resize((600, 992), Image.Resampling.NEAREST)
            assert np.array_equal(
                np.asarray(pix), np.asarray(crop).repeat(2, 0).repeat(2, 1)
            )
            out.paste(pix, (left, 143))
            for row in detail(img, images[0]):
                summary.append(
                    {
                        "seed": seed,
                        "view": (
                            "reference" if reference is not None else "alternate",
                            "cycles",
                            "A",
                            "B",
                        )[j],
                        **row,
                    }
                )
        out.save(d / f"detail-{seed}.png")
    save(d / "review.csv", summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
