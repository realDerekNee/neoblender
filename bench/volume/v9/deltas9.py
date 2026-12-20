"""Compare hashes and magnitudes separately from the fixed quality gate."""

import numpy as np
from PIL import Image
from after9 import shoot, root, digest, base, formal9, release, dump
from locations9 import sites
from gate9 import native, summary as aggregate
import sys


def diff(label, a, b):
    def read(p):
        if p.suffix == ".png":
            with Image.open(p) as image:
                return np.asarray(image.convert("RGB"), dtype=np.int16)
        if p.suffix == ".samples":
            return np.fromfile(p, "<u2").astype(np.int32)
        header = 8 if p.suffix == ".aov" else 0
        return np.fromfile(p, "<f4", offset=header).reshape(-1, 3)

    x, y = read(a), read(b)
    assert x.shape == y.shape
    delta = np.abs(x - y)
    assert np.isfinite(delta).all()
    return dict(
        group=label,
        name=a.name,
        before=digest(a),
        after=digest(b),
        elements=delta.size,
        changed_components=int((delta != 0).sum()),
        changed_pixels=int(np.count_nonzero(delta) if delta.ndim == 1 else np.count_nonzero(delta.max(-1))),
        mean_abs=float(delta.mean(dtype=np.float64)),
        max_abs=float(delta.max()),
    )


def compare():
    output = []
    for sub in ["sweep-80", "body-80"]:
        p = base / "formal" / sub
        for a in sorted(p.glob("*.aov")):
            for suffix in [".aov", ".samples", ".clean", ".png"]:
                f = a.with_suffix(suffix)
                output.append(diff(sub, f, base / release / sub / f.name))
    assert len(output) == 60
    for p in sorted((base / "formal24/windows").glob("crescent*.aov")):
        for suffix in [".aov", ".clean", ".png"]:
            f = p.with_suffix(suffix)
            output.append(diff("crescent", f, base / "post24/windows" / f.name))
            output.append(
                diff("crescent_same", base / "post24/windows" / f.name, base / "repeat24/windows" / f.name)
            )
    assert len(output) == 204
    paths = [base / d / "study/perfume" for d in ["rna-glass80", "rna-port-detail", "rna-port-same"]]
    summary = []
    for j, d in enumerate(paths):
        _, rows = native("perfume", d)
        group = [r for r in rows if r["frame"] in sites]
        assert len(group) == 3 and all(r["local"] and r["numeric"] for r in group)
        a = aggregate(group)
        summary.append(dict(tag=d.parents[1].name, **a))
        assert a["detail_ok"]
        if j > 0:
            for i in sites:
                k = f"{i-1:03d}.png"
                output.append(diff("port" if j == 1 else "same_binary", paths[j - 1] / k, d / k))
    dump(root / "deltas.csv", output)
    dump(root / "glints.csv", summary)
    for key in dict.fromkeys(r["group"] for r in output):
        for ext in (".aov", ".samples", ".clean", ".png"):
            sub = [r for r in output if r["group"] == key and r["name"].endswith(ext)]
            if sub:
                print(
                    key,
                    ext,
                    len(sub),
                    sum(r["before"] == r["after"] for r in sub),
                    sum(r["changed_pixels"] for r in sub),
                    max(r["max_abs"] for r in sub),
                    sum(r["mean_abs"] for r in sub) / len(sub),
                )


if __name__ == "__main__":
    if "repeat" in sys.argv:
        shoot("port-same", "perfume", 1792, 80, 3, sites)
        formal9.sampling(root)
        formal9.repeat("repeat24")
    compare()
