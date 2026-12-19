"""Paired runs of dense/compact survivor queues, under the existing lease."""

import sys
from lease import run, examples, root
from PIL import Image
import numpy as np


def take(name, packed, spp, threshold="0.004", minimum=110, width=1920):
    folder = root / "compact" / f"{name}-{width}-{spp}-{int(packed)}"
    folder.mkdir(exist_ok=True, parents=True)
    args = []
    for label in ("first", "warm"):
        p = folder / (label + ".nb")
        p.write_bytes((root / (name + ".nb")).read_bytes())
        args.append(p)
    print(
        run(
            [examples / "volume_frames", width, spp, *args],
            folder / "log.txt",
            NB_ADAPTIVE=threshold,
            NB_ADAPTIVE_MIN=str(minimum),
            NB_CORE_PACK=str(int(packed)),
            NB_DEBUG="1",
        ),
        flush=True,
    )
    return folder / "warm.png"


def paired(name, width, spp, threshold, minimum):
    paths = [take(name, pack, spp, threshold, minimum, width) for pack in (False, True)]
    a, b = (np.array(Image.open(p).convert("RGB"), dtype=np.int16) for p in paths)
    err = np.abs(a - b)
    print(name, "MAE/255", err.mean(), "Max", err.max(), "over2", (err > 2).sum(), flush=True)
    assert err.mean() < 0.2 and (err > 8).sum() < 0.001 * err.size


if __name__ == "__main__":
    if sys.argv[1] == "parity":
        for scene in ("stage", "perfume"):
            paired(scene, 640, 96, "0.02", 30)
        paired("phone", 1920, 448, "0.004", 110)
    else:
        take("phone", True, int(sys.argv[1]))
