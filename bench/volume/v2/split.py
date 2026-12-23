"""Blender's bundled Python. Check both independent 1024 spp halves in AgX."""

from pathlib import Path
import json, sys
import numpy as np
import PyOpenColorIO as ocio
import OpenImageIO as oiio

cfg = Path(sys.executable).resolve().parents[2] / "datafiles/colormanagement/config.ocio"
config = ocio.Config.CreateFromFile(str(cfg))
processor = config.getProcessor(
    ocio.ROLE_SCENE_LINEAR, "sRGB", "AgX", ocio.TRANSFORM_DIR_FORWARD
).getDefaultCPUProcessor()


def display(paths):
    a = np.zeros((1080, 1920, 3), dtype=np.float64)
    for p in paths:
        a += np.load(p)
    rgb = np.ascontiguousarray((a / len(paths))[::-1], dtype=np.float32)
    processor.applyRGB(rgb)
    return np.rint(rgb.clip(0, 1) * 255.0).astype(np.uint8)


def independent(name):
    f = Path("target/vol2/hero") / name
    rows = [json.loads(s) for s in (f / "timings.jsonl").read_text().splitlines()]
    assert len(set(r["seed"] for r in rows)) == len(rows)
    assert len(set(r["samples"] for r in rows)) == 1
    assert sum(r["samples"] for r in rows) == 2048
    data = [f / f"sample{i:03d}.npy" for i in range(len(rows))]
    n = len(data) // 2

    def compare(x, s):
        i = oiio.ImageInput.open(str(f / f"reference-{s}.png"))
        y = i.read_image(format=oiio.UINT8)[:, :, :3]
        i.close()
        diff = np.abs(x.astype(np.int16) - y)
        print(name, s, "OCIO vs Blender", diff.max(), diff.mean())
        assert diff.max() <= 1 and diff.mean() < 0.02

    compare(display(data), 2048)
    compare(display(data[:n]), 1024)
    im = oiio.ImageOutput.create(str(f / "holdout.png"))
    im.open(str(f / "holdout.png"), oiio.ImageSpec(1920, 1080, 3, oiio.UINT8))
    assert im.write_image(display(data[n:]))
    im.close()


if __name__ == "__main__":
    for name in sys.argv[1:]:
        independent(name)
