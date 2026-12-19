"""Post hoc error localization. These masks never enter the renderer or the gate."""

import sys

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from score5 import cases, csvout, here, luma, read, reference
from PIL import Image


def edge_stats(tag):
    rows = []
    for scene, ids in cases.items():
        for i in ids:
            ref = reference(scene, i).astype("f")
            y = luma(ref)
            edge = maximum_filter(y, 3) - minimum_filter(y, 3) >= 24
            if scene == "classroom":
                parts = {
                    "front": np.s_[640:, :],
                    "window": np.s_[:640, 1488:],
                    "inset": np.s_[844:1070, 1312:1920],
                }
            else:
                parts = {"metal": np.s_[306:614, 836:1764], "inset": np.s_[440:480, 1280:1320]}
            parts["full"] = np.s_[:, :]
            for name in [
                "film64",
                "base64",
                "base8",
                "control9",
                "coupled9",
                "hold9",
                tag,
                "high16",
                "high32",
                "previous",
            ]:
                if name == "previous":
                    if scene == "classroom":
                        img = np.asarray(
                            Image.open(here.parent / f"round4/sources/classroom-F{i:03}.png").convert("RGB")
                        )
                    else:
                        from score5 import take

                        img = take(here.parent / "round4/sources/blind-auto.mp4", i)
                else:
                    img = read(name, scene, i)[0]
                sq = np.mean((img - ref) ** 2, axis=2, dtype="f8")
                delta = np.abs(luma(img.astype("f")) - y)
                for region, area in parts.items():
                    mse = sq[area]
                    mask = edge[area]
                    rows.append(
                        dict(
                            scene=scene,
                            frame=i,
                            tag=name,
                            region=region,
                            mae=delta[area].mean(dtype="f8"),
                            mse=mse.mean(),
                            edge_fraction=mask.mean(),
                            edge_mse_contribution=(mask * mse).mean(),
                            other_mse_contribution=((~mask) * mse).mean(),
                        )
                    )
    csvout(here / "edges.csv", rows)


if __name__ == "__main__":
    edge_stats(sys.argv[1])
