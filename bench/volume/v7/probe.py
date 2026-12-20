"""Capture the estimator before and after OIDN, and actual per-pixel sample counts."""

from slot import base, dispatch
from pathlib import Path
from PIL import Image
import sys, numpy as np

coords = dict(
    phone=(720, 100, 656, 432),
    perfume=(552, 284, 832, 708),
    crescent=(540, 290, 738, 640),
    rose_feet=(872, 620, 644, 384),
)


def probe(tag, mode):
    d = base / tag
    folder = d / "probe"
    folder.mkdir(exist_ok=True)
    flags = dict(NB_DUMP_AOV=str(folder / "work"), DENOISE="1")
    if mode == "phone":
        flags.update(NB_ADAPTIVE=".01", NB_CORE_FOCUS="80", NB_CORE_PACK="1", NB_DEBUG="1")
        items = [("phone", i, 640, 42) for i in [16, 21, 26, 31, 60, 36]]
    elif mode == "pilot":
        flags.update(NB_PROBE_VARIANCE="1")
        items = [("perfume", i, 144, 42) for i in (31, 36)] + [("crescent", 36, 144, 42)]
    elif mode == "glass":
        items = [("perfume", i, 176, 42) for i in [31, 6, 36]] + [("crescent", 36, 176, 42)]
    else:
        raise ValueError(mode)
    jobs = []
    for n, f, spp, seed in items:
        src = base.parent / "vol5/edition" / n / f"{f-1:03d}.nb"
        dst = folder / f"{n}-{f}"
        if dst.with_suffix(".npz").is_file():
            continue
        assert src.is_file()
        jobs.append((src, dst, spp, seed))
    if not jobs:
        return
    inp = folder / (mode + ".txt")
    inp.write_text("".join(" ".join(map(str, j)) + "\n" for j in jobs))
    flags.update(NB_VOLUME_PROBE=str(inp))
    exe = next(d.glob("neoblender_render-*"))
    data, cost = dispatch(
        [exe, "volume_probe", "--ignored", "--test-threads=1", "--nocapture"],
        folder / (mode + ".log"),
        test=True,
        **flags,
    )
    print(data[-520:], cost)
    for src, dst, spp, seed in jobs:
        n = src.parent.name
        x, y, w, h = coords[n]
        aov = dst.with_suffix(".aov")
        assert tuple(np.fromfile(aov, np.uint32, count=2)) == (1920, 1080)
        a, b, c = np.memmap(aov, "<f4", "r", offset=8, shape=(3, 1080, 1920, 3))[
            :, y : y + h, x : x + w
        ].copy()
        clean = np.memmap(dst.with_suffix(".clean"), "<f4", "r", shape=(1080, 1920, 3))[
            y : y + h, x : x + w
        ].copy()
        counts = np.fromfile(dst.with_suffix(".samples"), "<u2").reshape(1080, 1920)
        assert np.isfinite(a).all() and np.isfinite(clean).all()
        print(src, np.unique(counts, return_counts=True))
        extra = {}
        if mode == "pilot":
            m = dst.with_suffix(".moment")
            extra["moment"] = np.fromfile(m, "<f4").reshape(1080, 1920)[y : y + h, x : x + w].copy()
            m.unlink()
        np.savez(
            dst.with_suffix(".npz"),
            **extra,
            raw=a,
            albedo=b,
            normal=c,
            clean=clean,
            spp=counts[y : y + h, x : x + w],
            xywh=coords[n],
        )
        for ext in (".aov", ".clean", ".samples"):
            dst.with_suffix(ext).unlink()


if __name__ == "__main__":
    for m in sys.argv[2:]:
        probe(sys.argv[1], m)
