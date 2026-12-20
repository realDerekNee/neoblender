"""Use the same OCIO processor as the independent halves. Blender's bundled Python."""

from pathlib import Path
import numpy as np, sys

sys.path.insert(0, "bench/volume/v2")
from split import processor


def display(a):
    p = np.array(a, order="C", dtype=np.float32, copy=True)
    processor.applyRGB(p)
    return np.rint(p.clip(0, 1) * 255).astype(np.uint8)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        d = Path(name)
        data = np.load(d)
        raw, clean = data["raw"], data["clean"]
        p = d.with_suffix(".display.npy")
        np.save(p, np.stack([display(clean + (raw - clean) * k) for k in [0, 0.25, 0.5, 0.75, 1]]))
