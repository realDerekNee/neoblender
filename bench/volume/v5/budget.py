"""Fixed-work regression trials only. Accuracy and times are always paired."""

import sys, shutil
from formats import study
from references import base

if __name__ == "__main__":
    source = base / sys.argv[1]
    for spp in map(int, sys.argv[2:]):
        d = base / (source.name + str(spp))
        d.mkdir(exist_ok=True)
        for f in ("volume_frames", "gpu_bench", "metal_pt.metal"):
            assert not (d / f).exists()
            shutil.copy2(source / f, d / f)
        study(d.name, ["crescent", "perfume", "lantern"], spp)
