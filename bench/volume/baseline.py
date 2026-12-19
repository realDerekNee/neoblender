"""Reproduce the scene-level still comparisons on the current build. Run the original 229325e only for base."""

from pathlib import Path
from bench import run
from confirm import settings

if __name__ == "__main__":
    for n in settings:
        run(n, "cyhi", 4096, runs=1)
        run(n, "cy1", "4,16,64", denoise=True)
        if n != "window":
            run(n, "cy0", "4,16,64,256" if n in ("beam", "haze") else "4,16,64")
        if n in ("beam", "haze"):
            run(n, "base", "4,16,64,256")
            run(n, "baseden", "4,16,64", denoise=True, NB_DENOISER="quality")
            run(n, "r1", "4,16,32,64,128,256")
        if n in ("smoke", "liquid"):
            run(n, "r2nn", "8,16,32,64", denoise=True, NB_DENOISER="metal-nn", NB_WAVEFRONT="0")
            run(n, "r2q", "16,64,128", denoise=True, NB_DENOISER="quality")
        if n == "haze":
            run(n, "r3", "4,16,64,256")
        if n == "window":
            run(n, "r3nn", "16,32,64,128", denoise=True, NB_DENOISER="metal-nn", NB_WAVEFRONT="0")
    clear = Path("target/clear.nb")
    clear.write_text(
        'env("dark_studio",strength=0)\n' + Path("bench/volume/liquid.nb").read_text().split("\n", 1)[1]
    )
    run("clear", "cyhi", 4096, runs=1, src=clear)
    for name, src in (("clear", clear), ("liquid", None)):
        run(name, "glassref", 512, 1, src=src)
        run(name, "glassmed", 128, src=src, denoise=True, NB_DENOISER="quality")
