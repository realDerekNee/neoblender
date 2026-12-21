"""Full frame reference with the original .blend seed and plain fixed 256 spp."""

import sys
from run12 import *
from stages import win, imgs, read8, measure, glints, getref
from intervals import save
from plates import arrange
import numpy as np


def job(f, r):
    z = root / "log" / f"still{f}"
    p = z.with_suffix(".json")
    path = Path("target/vol2/editable/perfume.blend").resolve()
    meta = json.loads((proof / "settings.json").read_text())
    assert sha(path) == meta["sha256"]
    p.write_text(
        json.dumps(
            dict(
                blend=str(path),
                cycles=meta[str(f)]["cycles"],
                frame=f,
                out=str(refs / f"cycles{f}"),
                regions=win,
            )
        )
    )
    result = r(
        z.name,
        [
            slot.lease.blender,
            "-b",
            "--factory-startup",
            "-Y",
            "-t",
            "3",
            "--python-exit-code",
            "1",
            "-P",
            u / "still.py",
            "--",
            p,
        ],
        z.with_suffix(".out"),
        z.with_suffix(".err"),
        {},
        limit=74,
    )
    assert result.count("FRAME_DONE ") == 2


def analyze():
    rows = []
    streaks = []
    for f in (16, 36):
        b, ref = getref(f)
        for stage in ["raw", "oidn"]:
            p = refs / f"cycles{f}-{stage}"
            meta = json.loads(p.with_suffix(".json").read_text())
            m = {k: np.array(v) for k, v in meta["regions"].items()}
            im = read8(p.with_suffix(".png"))
            k = dict(frame=f, seed=0, mode="cycles256", stage=stage)
            rows.extend(measure(im, m, b, ref, np.full((1080, 1920), 256), k))
            if f == 16:
                streaks.extend(glints(im, k))
    save(folder / "proof/cycles-256.csv", rows)
    save(folder / "proof/cycles-glints.csv", streaks)


def plates(run):
    tiles = []
    for f, area, factor in [
        (16, "glint", 5),
        (16, "lower", 2),
        (16, "left", 2),
        (36, "body", 2),
        (36, "bottle", 1),
    ]:
        rows = [[refs / f"cycles{f}-{s}.png", imgs / f"f{f}-0-fixed-{s}.png"] for s in ["raw", "oidn"]]
        tiles += arrange(folder, f"pair-{f}-{area}", win[area], rows, factor, run)
    save(folder / "proof/pair-tiles.csv", tiles)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        with ticket("same256", 149) as r:
            for f in (16, 36):
                job(f, r)
            plates(r)
    analyze()
