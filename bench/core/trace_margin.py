"""CPU-only inspection of the three 0.08 vs 0.09 seed pairs and the hot-frame tails.

Use the timed Studio view for the enlarged details. Every error here uses linear RGB.
The rectangles are fixed to trace_phone_report's display crops and never fed to sampling.
"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from PIL import Image
from product_linear import image
from trace_agx_check import build
from trace_agx_sheet import convert

CROPS = {
    "lens": (488, 71, 664, 247),
    "key": (703, 246, 795, 422),
    "panel": (565, 405, 657, 581),
}


def check(root):
    d = root / "round105"
    trials = read(d / "seed.csv")
    seeds = [r["seed"] for r in trials if r["mode"] == "refTrim"]
    assert len(set(seeds)) == len(seeds) == 3
    recorded = {(r["mode"], r["seed"]): r for r in trials}
    table = {r["mode"]: r for r in read(d / "speed.csv")}
    modes = ("cycles", "refView", "refTrim")
    all_pairs = read(d / "cross.csv")
    hot = []
    for n in (104, 105):
        folder = root / f"round{n}"
        for row in read(folder / "speed.csv"):
            mode = row["mode"]
            inputs = [r for r in read(folder / "seed.csv") if r["mode"] == mode]
            ms = []
            for r in inputs:
                data = json.loads(
                    (
                        folder / "phone_dark" / (mode + "_" + r["seed"]) / "actual.json"
                    ).read_text()
                )
                assert (
                    len(data["ms"]) == 3
                    and abs(np.median(data["ms"]) - float(r["ms"])) < 1e-5
                )
                ms.append(data["ms"])
            times = np.array(ms)
            assert (
                times.shape == (3, 3)
                and abs(np.median(np.median(times, axis=1)) - float(row["ms"])) < 1e-5
            )
            cases = [r for r in all_pairs if r["mode"] == mode and int(r["round"]) == n]
            assert len(cases) == 45
            hot.append(
                {
                    "round": n,
                    "mode": mode,
                    "hot_min_ms": times.min(),
                    "hot_max_ms": times.max(),
                    "hot_115_of_9": np.count_nonzero(times <= 115),
                    "seed_115_of_3": np.count_nonzero(np.median(times, axis=1) <= 115),
                    "qualified_of_45": sum(c["qualified"] == "True" for c in cases),
                    "margin_of_45": sum(c["margin"] == "True" for c in cases),
                    "max_energy_pct": max(abs(float(c["energy_pct"])) for c in cases),
                    "max_nrmse_pct": max(float(c["nrmse_pct"]) for c in cases),
                }
            )
    save(d / "robust.csv", hot)
    exe = build(studio=True)
    detail = []
    pic, draw, txt = canvas(2360, 1508)
    txt(32, 50, "手机    /    同一颗种子下的两档画质", 40, FG, True)
    txt(
        2328,
        50,
        "AgX    ·    暗角 0.1    ·    镜头、侧键、背板各放大两倍",
        28,
        SOFT,
        False,
        "rm",
    )
    for j, (mode, title) in enumerate(
        zip(
            modes,
            ("Cycles    /    0.05", "余量档    /    0.08", "速度档    /    0.09"),
            strict=True,
        )
    ):
        x = 32 + 776 * j
        price = float(table[mode]["ms"] if j else table["refTrim"]["cy_ms"])
        txt(x, 130, title, 31, (FG, MINT, GOLD)[j], True)
        txt(x + 752, 130, f"{price:.2f} ms", 29, FG, True, "rm")
    with TemporaryDirectory(dir=exe.parent) as tmp:
        for i, seed in enumerate(seeds):
            yp = 177 + 425 * i
            path = d / f"cycles/phone_dark_{seed}.f32"
            ref = image(path, 1280, 720).astype(float)
            cy, _ = convert(exe, path, Path(tmp) / "view.rgba", seed)
            for j, mode in enumerate(modes):
                x = 32 + 776 * j
                r = recorded[mode if j else "refTrim", seed]
                if not j:
                    view = cy
                    label = f"种子 {seed}    ·    实测 Cycles 成片"
                else:
                    directory = d / f"phone_dark/{mode}_{seed}"
                    frame = image(directory / "linear.f32", 1280, 720).astype(float)
                    with Image.open(directory / "phone_dark_128spp.png") as im:
                        view = im.convert("RGB")
                    label = f"线性 {float(r['raw_pct']):.3f}%    ·    能量 {float(r['bias_pct']):+.3f}%"
                for k, (name, crop) in enumerate(CROPS.items()):
                    box = view.crop(crop)
                    pic.paste(
                        box.resize(
                            (box.width * 2, box.height * 2), Image.Resampling.NEAREST
                        ),
                        (x + (0, 368, 568)[k], yp),
                    )
                    if j:
                        left, top, right, bottom = crop
                        a, b = (
                            frame[top:bottom, left:right],
                            ref[top:bottom, left:right],
                        )
                        detail.append(
                            {
                                "seed": seed,
                                "mode": mode,
                                "part": name,
                                "energy_pct": 100 * (a.sum() / b.sum() - 1),
                                "nrmse_pct": 100
                                * np.sqrt(np.square(a - b).sum() / np.square(b).sum()),
                                "squared_error_share_pct": 100
                                * np.square(a - b).sum()
                                / np.square(frame - ref).sum(),
                            }
                        )
                txt(x, yp + 384, label, 25, SOFT)
                elapsed = float(r["ms" if j else "cy_ms"])
                txt(x + 752, yp + 384, f"{elapsed:.2f} ms", 25, FG, False, "rm")
    draw.line((32, 1450, 2328, 1450), fill="#354458", width=2)
    txt(
        32,
        1482,
        "误差按全幅线性 RGB 计算。每行取该种子三次热帧的中位数，表头取三行的中位数。",
        24,
        SOFT,
    )
    pic.save(d / "detail.png")
    save(d / "detail.csv", detail)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
