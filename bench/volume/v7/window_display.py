"""Compare the identical development samples before and after OIDN, then apply AgX.
Run with Blender's bundled Python. Only CPU array operations, no rendering.
"""

import sys, csv
from pathlib import Path
import numpy as np
import OpenImageIO as oiio
from ocio_stages import display


def run(out):
    root = Path("target/vol7/glass/windows")
    rows = []
    for n, x, y in (("perfume", 696, 384), ("crescent", 792, 732)):
        ref = Path("target/vol2/hero") / n
        b = [
            np.array(np.load(p, mmap_mode="r")[::-1][y : y + 12, x : x + 12], dtype=float)
            for p in sorted(ref.glob("sample*.npy"))
        ]
        assert len(b) == 8
        target = display(np.mean(b, 0)).astype(float)
        f = oiio.ImageInput.open(str(ref / "reference-2048.png"))
        check = f.read_image(format=oiio.UINT8)[y : y + 12, x : x + 12, :3]
        f.close()
        assert np.abs(check - target).max() <= 1
        for kind in ("aov", "clean"):
            vectors = []
            for seed in (1237, 4580, 7923, 11266):
                f = root / f"{n}-{x}-{seed}"
                samples = np.fromfile(f.with_suffix(".samples"), "<u2")
                assert len(samples) == 128**2 and np.all(samples == 512)
                a = np.fromfile(
                    f.with_suffix("." + kind),
                    "<f4",
                    count=128 * 128 * 3,
                    offset=8 if kind == "aov" else 0,
                )
                vectors.append(a.reshape(128, 128, 3)[58:70, 58:70].astype(float))
            for j, v in enumerate(vectors + [np.mean(vectors, 0)]):
                diff = display(v).astype(float) - target
                row = dict(
                    scene=n,
                    x=x,
                    y=y,
                    kind=kind,
                    draw=j if j < 4 else "avg4",
                    red_mean=v[:, :, 0].mean(),
                    delta_R=diff[:, :, 0].mean(),
                    rms=np.mean(diff**2) ** 0.5,
                )
                rows.append(row)
                if j == 4:
                    print(row)
    with (out / "window-display.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
