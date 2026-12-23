"""Monster regression. Entry guides must be independent of walk survival."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_probes import buffers


def check(walk, control, spp):
    stem = f"neo_probe{spp}"
    job, off = [json.loads((folder / f"{stem}.json").read_text()) for folder in (walk, control)]
    if not (job["name"] == off["name"] == "monster" and off.get("no_walk") and not job.get("no_walk")):
        raise ValueError("expected Monster and a no-walk probe")
    for record in (job, off):
        record.setdefault("light_sampling", "auto")
        record.setdefault("smooth_falloff", False)
    if any(
        job[k] != off[k]
        for k in ("width", "height", "spp", "seeds", "diffuse", "light_sampling", "smooth_falloff")
    ):
        raise ValueError("different controls")
    for i, seed in enumerate(job["seeds"]):
        a, b = [buffers(folder / f"{stem}-{i}.aov") for folder in (walk, control)]
        if np.array_equal(a[0], b[0]):
            raise ValueError("subsurface toggle did not change the radiance")
        for key, x, y in zip(("albedo", "normal"), a[1:], b[1:], strict=True):
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("non-finite guide")
            rms = float(np.sqrt(np.mean((x - y) ** 2, dtype=np.float64)))
            print(seed, key, rms)
            if rms > 1e-5:
                raise ValueError(f"{key} depends on walk survival")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("walk", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("--spp", type=int, default=32)
    args = p.parse_args()
    check(args.walk, args.control, args.spp)
