"""Verify direct-light settings again after adding optional volume continuations."""

from pathlib import Path
from bench import run
from confirm import settings, seeds

if __name__ == "__main__":
    for n, (s, opts) in settings.items():
        run(n, "recheck", s, denoise=True, NB_DENOISER="quality", SEED=str(seeds[0]), **opts)
    for n in ("phone", "perfume", "stage"):
        src = Path("target/vol/cut") / (n + ".nb")
        run(n, "recut", "16,64", denoise=True, NB_DENOISER="quality", width=1280, src=src)
        if n == "phone":
            run(
                n,
                "recutad",
                80,
                denoise=True,
                NB_DENOISER="quality",
                width=1280,
                src=src,
                NB_CORE_AUX="selective",
                NB_ADAPTIVE="0.01",
            )
