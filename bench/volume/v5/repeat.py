"""Independent-seed controls. Never use these runs as benchmarks."""

from lease import run
from references import base
from variants import film
import sys, time


def repeat(version, n, spp):
    b = base / version
    for seed in (1789, 8737):
        d = b / str(seed) / n
        d.mkdir(exist_ok=True, parents=True)
        if (d / f"035_{spp}spp.png").exists():
            continue
        result = run(
            [b / "gpu_bench", "still", film / n / "035.nb", 1920, 1080, spp, 1, d],
            d / "trace.log",
            SEED=str(seed),
            DENOISE="1",
            NB_DUMP_AOV=str(d / "raw"),
        )
        assert '"device":"metal"' in result
        print(version, n, spp, seed, flush=True)
        time.sleep(1.6)


if __name__ == "__main__":
    for version in sys.argv[1:]:
        for n in ("perfume", "crescent"):
            repeat(version, n, 176 if version.endswith("176") else 208)
