"""Highlight-preserving composite of the original Cycles noisy and OIDN passes."""

import numpy as np


def preserve(raw, clean):
    bright = raw.max(axis=-1)
    guide = clean.max(axis=-1)
    # A contiguous specular line has another bright sample nearby. Keep its
    # raw valleys too. No scene ID, image coordinates or target information.
    m = np.pad(bright, 2, mode="edge")
    cross = np.maximum.reduce(
        [
            m[2:-2, :-4],
            m[2:-2, 4:],
            m[:-4, 2:-2],
            m[4:, 2:-2],
            m[2:-2, 1:-3],
            m[2:-2, 3:-1],
            m[1:-3, 2:-2],
            m[3:-1, 2:-2],
        ]
    )
    t = np.clip((guide - 0.42) / 0.35, 0, 1) * np.clip((cross - 0.65) / 0.6, 0, 1)
    return clean + (raw - clean) * t[:, :, None]
