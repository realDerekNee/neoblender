"""Symmetric linear-RGB gate shared by single frames, animation and scene sweeps."""

import numpy as np


def assess(a, b, x):
    a, b, x = (np.asarray(img, dtype=np.float64) for img in (a, b, x))
    if (
        a.shape != b.shape
        or x.shape != a.shape
        or a.ndim != 3
        or a.shape[-1] != 3
        or min(a.shape[:2]) < 1
        or not all(np.isfinite(v).all() for v in (a, b, x))
    ):
        raise ValueError("expected three finite H x W x RGB images")

    def rms(v):
        return float(np.mean(v * v) ** 0.5)

    error, noise, other = rms(x - a), rms(a - b), rms(x - b)
    # Physics audit r3/material-nodes.patch. The mean check deliberately uses
    # equal channel weights, with a 1% floor for values close to black.
    ref_rgb = (a.mean(axis=(0, 1)) + b.mean(axis=(0, 1))) / 2
    ref_lum = float(ref_rgb.mean())
    delta = x.mean(axis=(0, 1)) - ref_rgb
    energy_ok = (
        ref_lum > 0
        and abs(float(delta.mean())) <= 0.02 * ref_lum
        and all(abs(float(d)) <= 0.03 * max(float(v), 0.01 * ref_lum) for d, v in zip(delta, ref_rgb))
    )
    ratio = max(error, other) / noise if noise else (float("inf") if max(error, other) else 0.0)

    # The local 6% diagnostic is reported independently of the accepted gate.
    # array_split keeps edge pixels in non-square/non-divisible demo frames.
    def grid(img):
        h, w = img.shape[:2]
        if h % 4 == 0 and w % 4 == 0:
            return img.reshape(4, h // 4, 4, w // 4, 3).mean((1, 3))
        return np.array(
            [
                [t.mean((0, 1)) for t in np.array_split(line, min(4, w), axis=1)]
                for line in np.array_split(img, min(4, h), axis=0)
            ]
        )

    ref = grid((a + b) * 0.5)
    scale = max(ref_lum, np.finfo(float).eps)
    tiles = (grid(x) - ref) / np.maximum(ref, 0.05 * scale)
    y, col, ch = np.unravel_index(np.argmax(np.abs(tiles)), tiles.shape)
    tile = float(tiles[y, col, ch])
    return {
        "ratio": ratio,
        "ratio_42": error / noise if noise else (float("inf") if error else 0.0),
        "ratio_83": other / noise if noise else (float("inf") if other else 0.0),
        "energy_pct": 100 * float(delta.mean()) / scale,
        "channel_pct": 100 * float(np.max(np.abs(delta) / np.maximum(ref_rgb, 0.01 * scale))),
        "worst_tile_channel_pct": 100 * abs(tile),
        "signed_tile_pct": 100 * tile,
        "tile_x": int(col),
        "tile_y": int(y),
        "tile_channel": "RGB"[ch],
        "local_diagnostic": abs(tile) <= 0.06,
        "both_seeds": error <= noise and other <= noise,
        "energy_ok": bool(energy_ok),
        "passed": bool(error <= noise and other <= noise and energy_ok),
    }
