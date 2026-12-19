"""Run with Blender's Python to retain linear RGB from the independent EXR chunks."""

import json
from pathlib import Path

import numpy as np
import OpenImageIO as oiio

root = Path("../../neoblender-renderer")
dest = Path("target/energy")
dest.mkdir(parents=True, exist_ok=True)
for scene in ("phone_dark", "perfume_glass", "speaker_light", "water"):
    water = scene == "water"
    src = root / "caustics/reference/water" if water else root / "round1/eq5/ref_chunks" / scene
    chunks = sorted(src.glob("chunk*.exr"))
    spp = 2048 if water else 1024
    assert len(chunks) * spp == 8192
    data = None
    for i, file in enumerate(chunks):
        assert file.name == f"chunk_{i * spp:06}_{spp}.exr"
        handle = oiio.ImageInput.open(str(file))
        names = handle.spec().channelnames
        rgb = handle.read_image(format=oiio.FLOAT)[:, :, [names.index(k) for k in "RGB"]]
        handle.close()
        assert np.isfinite(rgb).all()
        if data is None:
            data = np.zeros_like(rgb, dtype=np.float64)
        data += rgb / len(chunks)
    np.save(dest / f"{scene}.npy", data.astype("<f4"))
    print(
        json.dumps(
            {"scene": scene, "shape": data.shape, "mean": data.mean(), "rgb": data.mean((0, 1)).tolist()}
        )
    )
