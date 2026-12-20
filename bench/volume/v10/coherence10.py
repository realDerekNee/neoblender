"""Untimed reconstruction study from recorded AOVs. Never feeds full-frame rendering."""

from guide10 import cases
from replay10 import fields, agx, hero, load, base, cycles, at, rmse, dump, W, blur
from locations9 import reference
from peaks import pair
from scipy.ndimage import maximum_filter, rank_filter
from PIL import Image
import numpy as np
import sys


def replay(step):
    # Box boundaries use 16 in the unmodified library. Other steps
    # must run in the matched, source-specialized test build.
    tag = "clear" if step == "16" else "cadence"
    folder = base / "captures" / ("guide-" + tag + "-" + step)
    if tag == "cadence":
        assert f"nb: compiling matched flight pilots {step} {step}" in (folder / "driver.log").read_text()
    data = []
    for section, i, (x, y, w, h), box in cases():
        if section == "body":
            continue
        stem = folder / f"{section}-{i}"
        a, b, s = fields(stem)
        support = np.max(a, axis=2) * (s >= 512)
        maximum = maximum_filter(support, 3, mode="constant", cval=0)
        third = rank_filter(support, 6, size=3, mode="constant", cval=0)
        strength = np.clip((maximum - 0.75) / 0.75, 0, 1) * np.minimum(1.0, (s / 2048.0) ** 0.5) * (s >= 512)

        def compare(candidate, label):
            row = dict(step=step, frame=i, section=section, mode=label)
            if box is not None:
                X, Y, dx, dy = box
                crop = at(candidate, X - x, Y - y, dx, dy)
                truth = at(load(hero("perfume", i)), *box)
                c = at(load(cycles["perfume", i]["path"]), *box)
                row.update(rmse=rmse(crop - truth), cy_rmse=rmse(c - truth))
                if i == 56:
                    row.update(line_error=rmse(at(crop - truth, 1182 - X, 360 - Y, 3, 90)))
            else:
                (X, Y, dx, dy), ref, rep = reference(i)
                l = at(candidate, X - x, Y - y, dx, dy) @ W
                residual = l - blur(l, 1.1)
                p = np.argwhere((residual >= 45) & (residual == maximum_filter(residual, 3)))
                row.update(count=len(p), hit=len(pair(p, ref, 1)), shared_hit=len(pair(p, rep, 1)))
            data.append(row)

        direct = agx(b + (a - b) * strength[:, :, None])
        truth = np.asarray(Image.open(stem.with_suffix(".png")).convert("RGB"))
        assert np.abs(truth - direct).max() <= 1
        for label, mask in [
            ("native", 1.0),
            ("coherent", 1 - np.clip((third - 4.0) / 4.0, 0, 1)),
            ("oidn", 0.0),
        ]:
            candidate = agx(b + (a - b) * (strength * mask)[:, :, None])
            compare(candidate, label)
    for label in ["native", "coherent", "oidn"]:
        choices = [r for r in data if r["mode"] == label]
        edges = [round(r["rmse"], 4) for r in choices if "rmse" in r]
        hit = [sum(r.get(c, 0) for r in choices) for c in ["count", "hit", "shared_hit"]]
        print(step, label, edges, hit)
    return data


if __name__ == "__main__":
    dump(base / "coherence.csv", [r for k in sys.argv[1:] for r in replay(k)])
