"""Independent noise replicates on the development set. One lease per frame."""

import sys
from pathlib import Path
from lease import examples, run

d = Path("target/vol4")


def draw(version):
    runner = (examples if version == "current" else d / "old/target/release/examples") / "gpu_bench"
    for n, spp in [("stage", 112), ("perfume", 208), ("crescent", 208)]:
        path = Path("target/vol3/film") / n / "035.nb"
        for seed in [1789, 8737]:
            out = d / "repeat" / version / str(seed) / n
            out.mkdir(parents=True, exist_ok=True)
            png = out / f"035_{spp}spp.png"
            if png.exists():
                raise ValueError(f"refusing to overwrite {png}")
            result = run(
                [runner, "still", path, 1920, 1080, spp, 1, out],
                out / "trace.log",
                DENOISE="1",
                SEED=str(seed),
            )
            assert png.exists() and '"device":"metal"' in result
            print(n, version, seed, result.strip()[-220:], flush=True)


if __name__ == "__main__":
    assert sys.argv[1] in ("current", "old")
    draw(sys.argv[1])
