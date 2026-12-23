"""Matched Cycles controls for two volume continuations. Always keep the direct-only controls separate."""

from bench import run, out
from pathlib import Path
import sys

names = ("beam", "haze", "smoke", "liquid", "window")


def scene(name):
    p = out / "multi" / (name + ".nb")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text((Path("bench/volume") / p.name).read_text().replace("fog=", "volume_bounces=2,fog=", 1))
    return p


if __name__ == "__main__":
    if "references" in sys.argv:
        for n in names:
            for b in (0, 2):
                run(n, f"cyb{b}", 1024, 1, bounces=b)
    if "test" in sys.argv:
        for n in names:
            path = scene(n)
            run(n, "multi", "64,128,256", src=path, denoise=True, NB_DENOISER="quality")
            run(n, "multiraw", 256, 1, src=path)
            run(n, "cymulti", 64, src=path, denoise=True, bounces=2)
    if "outside" in sys.argv:
        n = "outside"
        src = Path("bench/volume/outside.nb")
        direct = out / "external0" / src.name
        direct.parent.mkdir(parents=True, exist_ok=True)
        direct.write_text(src.read_text().replace("volume_bounces=2", "volume_bounces=0"))
        run(n, "external0", 256, denoise=True, src=direct, NB_DENOISER="quality")
        run(n, "external2", "64,128,256", denoise=True, NB_DENOISER="quality")
        run(n, "cyoutside", 64, denoise=True, bounces=2)
        run(n, "cyoutsidehi", 2048, 1, bounces=2)
    if "high" in sys.argv:
        for n in ("haze", "smoke", "liquid", "window"):
            run(n, "multihigh", 512, src=scene(n), denoise=True, NB_DENOISER="quality")
    if "outside-seeds" in sys.argv:
        from confirm import seeds

        for seed in seeds:
            run("outside", f"outside{seed}", "256,384", denoise=True, NB_DENOISER="quality", SEED=str(seed))
