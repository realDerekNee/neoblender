"""Quantify the two reported features, keeping each generation's corresponding reference."""

from io import BytesIO
from zipfile import ZipFile
from math import log10
import numpy as np
from PIL import Image
from compare_dev import unpack
from score14 import p, g, q, read


def run():
    rows = []
    u = p.parent / "round13"
    t = p.parent / "round12"
    for generation, folder, stream in ((13, t, u / "attic-u16.mp4"), (14, p, p / "attic.mp4")):
        names = [
            (s["reason"], s["crop"])
            for s in read("attic-review")["stills"]
            if s["reason"] in ("metal", "eye")
        ]
        assert len(names) == 2
        loc = next(n for n in range(4) if 201 in g.ids[n * 5 : n * 5 + 5])
        with ZipFile(folder / f"attic-truth-{loc}.zip") as blob:
            ref = np.asarray(Image.open(BytesIO(blob.read("201.png"))).convert("RGB")).astype("f")
        for arm, path in (("64", folder / "attic-64.mp4"), ("candidate", stream)):
            image = unpack(path, 201).astype("f")
            for section, (x, y, r, b) in names:
                box = np.s_[y:b, x:r]
                target = ref[box]
                test = image[box]
                e = g.assess6.luma(test) - g.assess6.luma(target)
                energy = np.mean((test - target) ** 2, dtype="f8")
                dy, dx = np.gradient(e)
                a, c = np.gradient(g.assess6.luma(target))
                strong = np.hypot(a, c) > 12
                rows.append(
                    dict(
                        round=generation,
                        section=section,
                        arm=arm,
                        x=x,
                        y=y,
                        pixels=e.size,
                        psnr=10 * log10(255**2 / energy),
                        mae=float(abs(e).mean()),
                        edge_count=int(strong.sum()),
                        edge_mae=float(abs(e[strong]).mean()),
                        gradient_error=float(np.hypot(dx, dy)[strong].mean()),
                        sha=q.sha(path),
                    )
                )
    g.save(p / "attic-F201-detail.csv", rows)


if __name__ == "__main__":
    run()
