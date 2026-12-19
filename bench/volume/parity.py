"""Backend smoke test. No rows here enter speed tables."""

from bench import run, out
from score import pixels, metrics

if __name__ == "__main__":
    n = "smoke"
    src = out / "multi" / (n + ".nb")
    for tag, backend, wave in [("wave", "gpu", "1"), ("fused", "gpu", "0"), ("cpu", "cpu", "0")]:
        run(n, tag, 32, runs=1, width=128, src=src, NB_WAVEFRONT=wave, BENCH_DEVICE=backend)
    img = lambda tag: pixels(out / tag / f"{n}_32spp.png")
    for mode in ("fused", "cpu"):
        print(mode, metrics(img(mode), img("wave")), "mean", img(mode).mean() * 255, img("wave").mean() * 255)
