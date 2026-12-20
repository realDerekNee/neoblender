"""Score both frozen candidates, including tails and the two lens defects."""

import sys
from pathlib import Path
from statistics import median

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, MINT, canvas
from PIL import Image
from product_linear import load
from trace_agx_check import build
from trace_agx_sheet import convert
from trace_closeup import stat
from trace_detail_gate import image
from trace_heat import layers
from trace_plate import LENS, diagnostic, plate
from trace_scanlines import PHONE


def score(root, n=150, render=True):
    d = root / f"round{n}"
    jobs = [r["job"] for r in load(d / "batch.json")["jobs"]]
    modes = list(dict.fromkeys(j["mode"].split("_")[0] for j in jobs))
    truth = {
        int(f.stem.split("_")[-1]): f
        for m in range(142, 145)
        for f in (root / f"round{m}/cycles").glob("phone_dark_*.f32")
    }
    assert len(truth) == 9 and {j["seed"] for j in jobs} == truth.keys()
    mask = plate(
        np.stack([image(p)[LENS] for p in truth.values()]).astype(float).mean(0)
    )
    hot = []
    score = []
    defects = []
    for j in jobs:
        seed = j["seed"]
        mode = j["mode"].split("_")[0]
        p = d / PHONE / j["mode"]
        r = load(p / "actual.json")
        assert (
            r["linear_hash"] == pm.digest(p / "linear.f32")
            and not any(r["limits"])
            and not r["drift"]
        )
        frames = (p / "gpu.log").read_text().split("hb: metal wf")[2:]
        for i, (f, ms, t, den) in enumerate(
            zip(frames, r["ms"], r["trace"], r["den"], strict=True)
        ):
            hot.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "frame": i + 1,
                    "ms": ms,
                    "trace": t,
                    "den": den,
                    "other": ms - t - den,
                    **layers(f),
                    "budget": ms <= 100.7,
                }
            )
        a = image(p / "linear.f32").astype(float)
        defects.append(diagnostic(a[LENS], image(truth[seed])[LENS], mask, seed, mode))
        for s, b in truth.items():
            bias, err = stat(a, image(b).astype(float))
            score.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "target": s,
                    "bias": bias,
                    "nrmse": err,
                    "pass": abs(bias) <= 2 and err <= 6,
                }
            )
    for key, data in [("hot", hot), ("quality", score), ("lens", defects)]:
        save(d / f"{key}.csv", data)
    for mode in modes:
        h = [r for r in hot if r["mode"] == mode]
        q = [r for r in score if r["mode"] == mode]
        assert len(h) == 27 and len(q) == 81
        print(
            mode,
            sum(z["budget"] for z in h),
            sum(z["pass"] for z in q),
            np.round(
                [
                    median(z["ms"] for z in h),
                    max(z["ms"] for z in h),
                    median(z["trace"] for z in h),
                    median(z["den"] for z in h),
                    max(z["nrmse"] for z in q),
                    max(abs(z["bias"]) for z in q),
                ],
                3,
            ),
        )
        for z in defects:
            if z["seed"] in (37447, 18427) and z["mode"] == mode:
                print(
                    z["seed"],
                    z["dip_count"],
                    round(z["patch_pct"], 2),
                    round(z["point"] - z["point_ref"], 4),
                )
    if not render:
        return
    exe = build(True)
    w = 573 * (len(modes) + 1)
    p, _, title = canvas(w, 1266)
    title(
        26, 35, "固定暗斑位置    /    每列使用同一个 AgX 显示与镜头暗角", 27, FG, True
    )
    for i, s in enumerate([18427, 37447]):
        paths = [truth[s], *[d / PHONE / f"{mode}_{s}/linear.f32" for mode in modes]]
        native, _, label = canvas(1320, 775 * (1 + len(modes)))
        for col, path in enumerate(paths):
            name = "Cycles 128" if not col else modes[col - 1][3:]
            pic = convert(exe, path, pm.work / "same-studio.rgba", str(s))[0].convert(
                "RGB"
            )
            label(
                20, 26 + col * 775, f"{name}   /   {s}   ·   1280 × 720", 22, MINT, True
            )
            native.paste(pic, (20, 49 + 775 * col))
            crop = pic.crop((488, 71, 664, 247))
            title(24 + col * 573, 90 + i * 590, f"{name}   ·   {s}", 21, MINT, True)
            p.paste(
                crop.resize((528, 528), Image.Resampling.NEAREST),
                (24 + col * 573, 115 + i * 590),
            )
        native.save(d / f"full-{s}.png")
    p.save(d / "lens.png")


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve(), int(sys.argv[2]), "quick" not in sys.argv)
