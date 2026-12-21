"""Paired linear RGB quality, exposure checks and complete-suite aggregation."""

from pathlib import Path
import math
from statistics import geometric_mean, median

import numpy as np
from PIL import Image

if __package__:
    from .release_policy import require_fresh_guides
else:
    from release_policy import require_fresh_guides


SUITE = ("phone_dark", "perfume_glass", "speaker_light", "classroom", "monster",
         "volume", "water", "film", "spring", "junk")


def load(path, shape=None):
    path = Path(path)
    if path.suffix == ".npy":
        x = np.load(path, allow_pickle=False)
    elif path.suffix in (".f32", ".rgb"):
        if shape is None:
            raise ValueError("raw image requires dimensions")
        x = np.fromfile(path, dtype="<f4").reshape(shape)
    else:
        x = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0
    if x.ndim != 3 or x.shape[-1] != 3 or (shape and x.shape != shape) or not np.isfinite(x).all():
        raise ValueError("invalid image or wrong resolution")
    return x.astype(np.float64)


def score(x, ref):
    """Remove only a global RGB offset. Keep texture loss and local errors in the residual."""
    x = np.asarray(x, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if x.shape != ref.shape or x.ndim != 3 or x.shape[-1] != 3 or not x.size:
        raise ValueError("incompatible images")
    if not np.isfinite(x).all() or not np.isfinite(ref).all():
        raise ValueError("nonfinite image")
    scale = np.mean(ref * ref)
    mean = np.mean(ref, axis=(0, 1))
    if scale <= 0 or np.min(mean) <= 0:
        raise ValueError("black reference channel")
    d = x - ref
    avg = d.mean(axis=(0, 1))
    mse = (d * d).mean()
    # Compute the variance directly to avoid cancellation for a near-constant error.
    noise = np.var(d, axis=(0, 1)).mean()
    rel = 100 * avg / mean
    return dict(noise_pct=float(100 * np.sqrt(noise / scale)), nrmse_pct=float(100 * np.sqrt(mse / scale)),
                bias_pct=float(100 * d.mean() / ref.mean()), rgb_pct=rel.tolist(), worst_pct=float(np.max(abs(rel))),
                negative=int((x < 0).sum()), psnr=float(-10 * np.log10(max(1.e-16, mse))))


def _finite(x):
    return not isinstance(x, (bool, np.bool_)) and isinstance(x, (float, int, np.integer, np.floating)) and math.isfinite(x)


def valid_energy(row):
    try:
        rgb = row["rgb_pct"]
        return (len(rgb) == 3 and all(_finite(x) and abs(x) <= 3 for x in rgb)
                and _finite(row["bias_pct"]) and abs(row["bias_pct"]) <= 2
                and _finite(row["worst_pct"]) and 0 <= row["worst_pct"] <= 3
                and math.isclose(max(map(abs, rgb)), row["worst_pct"], rel_tol=0, abs_tol=1e-9)
                and _finite(row["noise_pct"]) and row["noise_pct"] >= 0)
    except (KeyError, ValueError, TypeError, OverflowError):
        return False


def passes(neo, cycles):
    return valid_energy(neo) and valid_energy(cycles) and neo["noise_pct"] <= cycles["noise_pct"]


def _fresh_guides(record):
    # Some receipts store the request on the envelope and the observed hits
    # on the result. Neither can contradict a clean comparison.
    try:
        require_fresh_guides(record.get("flags", {}))
    except ValueError:
        return False
    return record.get("guide_hits", 0) in (0, "0")


def time_of(rows, seeds, control):
    """Compare every required seed of one signed-off recipe to the measured control."""
    if not isinstance(control, dict) or not rows or not seeds or len(rows) != len(seeds):
        return None
    pair = [*rows, control]
    for r in pair:
        if not isinstance(r, dict) or r.get("clean") is not True or not isinstance(r.get("row"), dict):
            return None
        if not _fresh_guides(r) or not _fresh_guides(r["row"]):
            return None
        ms = r["row"].get("warm_ms")
        if not _finite(ms) or ms <= 0 or not valid_energy(r.get("linear")):
            return None
        if not r.get("tag") or not isinstance(r["tag"], str) or type(r.get("cap")) is not int or r["cap"] < 1:
            return None
        if type(r.get("seed")) is not int or r["seed"] < 0:
            return None
    if sorted(r["seed"] for r in rows) != sorted(set(seeds)):
        return None
    if len({(r["cap"], r["tag"]) for r in rows}) != 1 or rows[0]["tag"].startswith("diag-"):
        return None
    if control["tag"] != "cycles" or any(r["tag"] == "cycles" for r in rows):
        return None
    for k in ("head", "scene", "owner", "reference"):
        if not control.get(k) or any(r.get(k) != control[k] for r in rows):
            return None
    if not all(passes(r["linear"], control["linear"]) for r in rows):
        return None
    return median(r["row"]["warm_ms"] for r in rows)


def summarize(rows):
    """Require the full internal suite, a single runtime and a verified movie."""
    if len(rows) != len(SUITE) or {r["scene"] for r in rows} != set(SUITE):
        return None
    for k in ("head", "machine", "blender"):
        if not rows[0].get(k) or any(r.get(k) != rows[0][k] for r in rows):
            return None
    rates = {}
    for row in rows:
        if not _fresh_guides(row) or row.get("certified") is not True or row.get("physical") is not True:
            return None
        if row["scene"] == "perfume_glass" and row.get("detail_200pct") is not True:
            return None
        if row["scene"] == "film" and row.get("temporal") is not True:
            return None
        if not all(_finite(row.get(k)) and row[k] > 0
                   for k in ("cycles_ms", "neo_ms")):
            return None
        rates[row["scene"]] = row["cycles_ms"] / row["neo_ms"]
    worst = min(rates.values())
    return dict(geomean=geometric_mean(rates.values()), worst=worst,
                slowest=[k for k, rate in rates.items() if rate == worst])
