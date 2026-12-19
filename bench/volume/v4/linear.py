"""Diagnostics in scene-linear light. Extra samples never enter the delivery or performance table."""

from pathlib import Path
import sys, struct
import numpy as np
from capture import base, film
from lease import examples, run, root
from evidence import table

cases = [("stage", 112, 240, 132), ("stage", 448, 240, 132), ("perfume", 208, 696, 384)]


def main(mode):
    rows = []
    for name, spp, x, y in cases:
        dst = base / "diagnostic" / f"{name}-{spp}"
        path = dst / "035.nb"
        if mode == "render":
            dst.mkdir(exist_ok=False, parents=True)
            path.write_bytes((film / name / "035.nb").read_bytes())
            print(
                run(
                    [examples / "volume_frames", 1920, spp, path],
                    dst / "log.txt",
                    NB_DUMP_AOV=str(dst / "pre"),
                )[-180:],
                flush=True,
            )
        assert path.read_bytes() == (film / name / "035.nb").read_bytes()
        f = dst / "pre.aov"
        with f.open("rb") as stream:
            assert struct.unpack("<II", stream.read(8)) == (1920, 1080)
        raw = np.memmap(f, dtype="<f4", mode="r", offset=8, shape=(3, 1080, 1920, 3))[0]
        ref = np.load(root / "hero" / name / "mean.npy", mmap_mode="r")[::-1]
        for k in (0, 12, 36):
            cut = np.s_[y - k : y + 12 + k, x - k : x + 12 + k]
            a, b = [v[cut].mean((0, 1)) for v in (raw, ref)]
            for ch, one, two in zip("RGB", a, b):
                rows.append(
                    dict(
                        scene=name,
                        spp=spp,
                        x=x - k,
                        y=y - k,
                        size=k * 2 + 12,
                        channel=ch,
                        raw=one,
                        ref2048=two,
                        bias_pct=100 * (one / two - 1),
                    )
                )
    if mode != "render":
        table(Path(mode) / "linear.csv", rows)


if __name__ == "__main__":
    main(sys.argv[1])
