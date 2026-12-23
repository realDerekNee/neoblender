"""Paired raw-radiance noise and denoising-guide stability in linear space."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def buffers(path):
    w, h = map(int, np.fromfile(path, dtype="<u4", count=2))
    if path.stat().st_size != 8 + 36 * w * h or w * h == 0:
        raise ValueError(path)
    return np.memmap(path, dtype="<f4", mode="r", offset=8, shape=(3, h, w, 3))


def concentration(delta):
    """Share of the paired variance from extreme pixels. Do not trim them."""
    values = np.mean(delta, axis=-1, dtype=np.float64).ravel()
    total = values.sum()
    if not total > 0 or not np.isfinite(total):
        raise ValueError("non-positive or invalid paired variance")
    n = min(10, values.size)
    tail = max(1, int(values.size * 0.001))
    return dict(
        peak_pixel_rms=float(np.sqrt(values.max())),
        top10_fraction=float(np.partition(values, -n)[-n:].sum() / total),
        top_1_per_mille_fraction=float(np.partition(values, -tail)[-tail:].sum() / total),
    )


def summary(folder, backend, budget):
    stem = f"{backend}_probe{budget}"
    job = json.loads((folder / (stem + ".json")).read_text())
    a, b = [buffers(folder / (stem + f"-{i}.aov")) for i in (0, 1)]
    if (
        a.shape != b.shape
        or a.shape[1:3] != (job["height"], job["width"])
        or job["seeds"][0] == job["seeds"][1]
        or not job["ref"]
    ):
        raise ValueError(stem)
    if np.allclose(a[0], b[0], rtol=1e-5, atol=1e-6):
        raise ValueError("identical radiance")
    row = dict(scene=job["name"], variant=folder.name, engine=backend, spp=job["spp"], seeds=job["seeds"])
    for key, x, y in zip(["radiance", "albedo", "normal"], a, b, strict=True):
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(stem)
        delta = (x - y) ** 2 * 0.5
        row[key + "_rms"] = float(np.sqrt(delta.mean(dtype=np.float64)))
        row[key + "_mean"] = float(0.5 * (x.mean(dtype=np.float64) + y.mean(dtype=np.float64)))
        row[key + "_rms_signal"] = float(np.sqrt((x * y).mean(dtype=np.float64)))
        if key == "radiance":
            row["radiance_relative"] = row[key + "_rms"] / max(1e-6, row[key + "_mean"])
            row.update(concentration(delta))
            row["p99_abs"] = float(np.quantile(np.abs(x - y), 0.99))
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--spp", default=32, type=int)
    a = p.parse_args()
    rows = []
    for d in sorted(a.folders):
        for engine in ("cycles", "neo"):
            if (d / f"{engine}_probe{a.spp}.json").is_file():
                row = summary(d, engine, a.spp)
                rows.append(row)
                print(
                    d.parent.name,
                    d.name,
                    engine,
                    *[
                        round(row[k], 5)
                        for k in (
                            "radiance_rms",
                            "radiance_mean",
                            "radiance_relative",
                            "albedo_rms",
                            "normal_rms",
                        )
                    ],
                )
    if not rows:
        raise ValueError("no probes")
    with a.output.open("w", newline="") as f:
        output = csv.DictWriter(f, fieldnames=rows[0])
        output.writeheader()
        output.writerows(rows)
