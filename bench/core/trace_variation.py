"""Diagnose independent-seed variation separately from the measured paired gate."""

import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import read
from PIL import Image
from product_linear import image


def diagnostic(root, n):
    d = root / f"round{n}"
    cycle = d / "cycles" if (d / "cycles").exists() else root / "round70/cycles"
    raw = read(d / "seed.csv")
    delta = []
    energy = []
    for k in read(d / "speed.csv"):
        mode = k["mode"]
        if k["scene"] != "phone_dark":
            continue
        rows = [v for v in raw if v["mode"] == mode and v["scene"] == k["scene"]]
        assert len(rows) == 3

        def frames(path, rows=rows):
            return np.stack([image(path(r["seed"]), 1280, 720) for r in rows]).astype(
                float
            )

        x = frames(lambda s, mode=mode: d / f"phone_dark/{mode}_{s}/linear.f32")
        y = frames(lambda s: cycle / f"phone_dark_{s}.f32")
        meanx, meany = x.mean(0), y.mean(0)
        val = (x - y) ** 2
        denom = (y * y).mean()
        paired = val.mean()
        a, b = x - meanx, y - meany
        components = {
            "mean_diff": (meanx - meany) ** 2,
            "neo_var": np.square(a).mean(0),
            "cycle_var": np.square(b).mean(0),
            "pair_corr": -2 * (a * b).mean(0),
        }
        assert np.allclose(
            sum(components.values()), val.mean(0), rtol=1e-11, atol=1e-14
        )
        part = {"mode": mode, "rms": 100 * np.sqrt(paired / denom)}
        part.update(
            {
                key + "_share_pct": 100 * f.mean() / paired
                for key, f in components.items()
            }
        )
        for label, cut in [
            ("lens", np.s_[70:250, 490:646]),
            ("rim", np.s_[60:720, 733:788]),
            ("panel", np.s_[250:635, 526:730]),
        ]:
            part[label + "_share_pct"] = (
                100 * val.mean(0)[cut].sum() / val.mean(0).sum()
            )
        energy.append(part)
        for i, r in enumerate(rows):
            assert (
                abs(
                    100 * np.sqrt(val[i].sum() / np.square(y[i]).sum())
                    - float(r["raw_pct"])
                )
                < 1e-6
            )
        if n in (103, 104):
            control = [v for v in raw if v["mode"] == "refSplit"]
            for i, r in enumerate(rows):
                s = r["seed"]
                (base,) = [a for a in control if a["seed"] == s]
                ref = image(
                    d / f"phone_dark/refSplit_{s}/linear.f32", 1280, 720
                ).astype(float)
                err = x[i] - ref
                file = f"phone_dark_{r['spp']}spp.png"
                png = d / "phone_dark" / f"{mode}_{s}" / file
                baseline = (
                    d
                    / "phone_dark"
                    / f"refSplit_{s}"
                    / f"phone_dark_{base['spp']}spp.png"
                )
                differences = np.count_nonzero(
                    np.asarray(Image.open(png)) != np.asarray(Image.open(baseline))
                )
                # Independent runs may differ at the OIDN output. The
                # strict same-input test is in trace_agx_check.py.
                against_join = ""
                if n == 103 and mode == "refView":
                    joined = d / "phone_dark" / f"refJoin_{s}" / file
                    against_join = np.count_nonzero(
                        np.asarray(Image.open(png)) != np.asarray(Image.open(joined))
                    )
                delta.append(
                    {
                        "mode": mode,
                        "seed": s,
                        "reference": "refSplit",
                        "same_counts": r["checks"] == base["checks"],
                        "same_image": r["hash"] == base["hash"],
                        "spp_delta": float(r["avg_spp"]) - float(base["avg_spp"]),
                        "changed": np.any(err != 0, 2).sum(),
                        "rgba_changes": differences,
                        "against_join": against_join,
                        "abs_max": np.abs(err).max(),
                        "nrmse_pct": 100
                        * np.sqrt((err * err).sum() / (ref * ref).sum()),
                    }
                )
    save(d / "variation.csv", energy)
    if delta:
        save(d / "paired.csv", delta)
    print("variance groups", len(energy), "paired trials", len(delta))


if __name__ == "__main__":
    diagnostic(Path(sys.argv[1]), int(sys.argv[2]))
