"""Compare the prefilter inputs at identical product settings, before tuning sample budgets."""

import sys
from pathlib import Path

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from product_linear import image, load, tile
from trace_split_report import cy


def compare(root):
    d = root / "round88"
    scene = "perfume_glass"
    ids = cy(root / "round84", 233)[-1]
    yy, xx = np.indices(ids.shape)
    bottom = (yy >= 260) & (yy < 406) & (xx >= 24) & (xx < 240)
    masks = {
        "bottom": bottom,
        "direct": bottom & (ids == 1),
        "table": bottom & (ids == 5),
        "strip": (yy >= 19) & (yy < 133) & (xx >= 46) & (xx < 254),
    }
    assert masks["direct"].sum() + masks["table"].sum() == bottom.sum() == 31536
    a, b = "ideal128", "base128"
    known = {
        (r["mode"], int(r["seed"])): r
        for r in read(d / "seed.csv")
        if r["scene"] == scene
    }
    ref = []
    frames = {a: [], b: []}

    def region(path):
        return image(path, 1280, 720)[192:608, 512:768].astype(float)

    for seed in pm.seeds:
        ref.append(region(root / f"round70/cycles/{scene}_{seed}.f32"))
        plans = []
        for label in (a, b):
            src = d / scene / f"{label}_{seed}"
            assert pm.digest(src / "linear.f32") == known[label, seed]["hash"]
            frames[label].append(region(src / "linear.f32"))
            plans.append(load(src / "plan.json")["flags"])
        assert {**plans[0], "NB_CORE_GUIDE_HDR": "1"} == plans[1]
        assert known[a, seed]["checks"] == known[b, seed]["checks"]
    ref = np.stack(ref)
    result = []
    for label, f in frames.items():
        for name, mask in masks.items():
            y = ref[:, mask]
            diff = np.stack(f)[:, mask] - y
            err = (diff**2).mean()
            mean_err = (diff.mean(0) ** 2).mean()
            result.append(
                {
                    "mode": label,
                    "region": name,
                    "pixels": int(mask.sum()),
                    "bias_pct": 100 * diff.mean() / y.mean(),
                    "mean_image_nrmse_pct": 100
                    * np.sqrt(mean_err / (y.mean(0) ** 2).mean()),
                    "mean_share_pct": 100 * mean_err / err,
                    "worst_pct": 100
                    * np.sqrt(((diff**2).mean((1, 2)) / (y**2).mean((1, 2))).max()),
                }
            )
    save(d / "hdr.csv", result)
    x0, y0, w, h = 24, 260, 216, 146

    def crop(arr):
        return arr.mean(0)[y0 : y0 + h, x0 : x0 + w]

    ref = crop(ref)
    out, _, text = canvas(1440, 875)
    text(40, 50, "香水瓶底    /    只换降噪前的辅助图", 36, FG, True)
    text(
        1400,
        50,
        "Metal    ·    16 样本首检    ·    128 上限    ·    三种子均值",
        21,
        SOFT,
        False,
        "rm",
    )
    for i, (title, frame) in enumerate(
        [
            ("Cycles", ref),
            ("理想镜面辅助图", crop(np.stack(frames[a]))),
            ("沿光路保留 HDR", crop(np.stack(frames[b]))),
        ]
    ):
        x = 40 + 460 * i
        text(x, 112, title, 25, FG, True)
        out.paste(tile(frame, 432, 292), (x, 142))
        if i:
            diff = np.abs(ref - frame)
            out.paste(tile(5 * diff, 432, 292), (x, 464))
            vals = [r for r in result if r["region"] == "bottom"][i - 1]
            text(
                x,
                798,
                f"瓶底线性误差   {vals['mean_image_nrmse_pct']:.2f}%",
                24,
                MINT if i == 2 else GOLD,
                True,
            )
        else:
            labels = np.where(
                (ids[y0 : y0 + h, x0 : x0 + w] == 1)[..., None],
                [0.22, 0.63, 0.52],
                [0.12, 0.24, 0.45],
            )
            out.paste(tile(labels, 432, 292), (x, 464))
            text(x, 798, "青色为直视瓶身，蓝色为台面", 23, SOFT)
    text(
        40,
        850,
        "下排右侧为与 Cycles 的线性绝对差 × 5。区域固定，物体索引只用于分析。",
        20,
        SOFT,
    )
    out.save(d / "hdr.png")
    for r in result:
        print(r["mode"], r["region"], *(round(r[k], 4) for k in list(r)[3:]))


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve())
