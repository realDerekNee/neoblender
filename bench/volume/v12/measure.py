"""Check R10, then compare at common film coordinates and fixed declared budgets."""

from pathlib import Path
import sys
import numpy as np
from intervals import PARTS, load, save

narrow = (806, 717, 12, 12)
body = (720, 690, 244, 124)
bottle = (584, 64, 752, 984)
fields = dict(tiny=narrow, body=body, bottle=bottle)


def pieces(z):
    d = z["data"].astype(np.float64)
    f = {str(k).split(".")[1]: d[..., i : i + 3] for i, k in enumerate(z["names"]) if k.endswith(".R")}
    v = {
        k: (f[k + " Direct"] + f[k + " Indirect"]) * f.get(k + " Color", 1.0)
        for k in ["Glossy", "Transmission", "Volume", "Diffuse"]
    }
    split = np.stack([v["Volume"] + v["Diffuse"], v["Glossy"], v["Transmission"]], axis=2)
    return split, f["Combined"], f


def roi(a, src, region):
    x, y, w, h = region
    x -= src[0]
    y -= src[1]
    assert x >= 0 and y >= 0 and x + w <= a.shape[1] and y + h <= a.shape[0]
    return a[y : y + h, x : x + w]


def rpt(root, output):
    g = load(output / "r10/paths.csv")
    rows = []
    for f in sorted(Path("target/vol10/split").glob("cycles-*.npz")) + sorted(root.glob("repeat-*.npz")):
        prefix, seed = f.stem.split("-")
        a, total, z = pieces(np.load(f))
        a, total = map(lambda v: v[10:22, 10:22], [a, total])
        actual = a.mean((0, 1))
        data = np.array(
            [
                [
                    float(
                        next(
                            r[c]
                            for r in g
                            if r["build"] == "cycles" and r["seed"] == seed and r["branch"] == k
                        )
                    )
                    for c in "RGB"
                ]
                for k in PARTS[:3]
            ]
        )
        delta = np.max(abs(actual - data))
        if prefix == "cycles":
            assert delta < 1e-12
        rows.append(
            dict(
                source=prefix,
                seed=seed,
                combined_R=total[:, :, 0].mean(),
                split_R=actual.sum(0)[0],
                trans_R=actual[2, 0],
                max_diff_vs_csv=delta,
                direct_R=(z["Transmission Direct"] * z["Transmission Color"])[10:22, 10:22, 0].mean(),
                residual_R=(total - a.sum(2))[:, :, 0].mean(),
                max_abs_residual=np.max(np.abs(total - a.sum(2))),
            )
        )
    save(output / "repeat.csv", rows)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    rpt(d / "references", d / "proof")
