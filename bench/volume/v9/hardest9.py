"""Report the weakest frame by the declared detail criterion, then expose the worst tile.
No recomputation of any render or pass/fail decision.
"""

from pathlib import Path
from PIL import Image
import numpy as np
from plates9 import old, hero, render_crops
from evidence import table
import csv


def pixels(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def worst(a, b, w, h):
    sq = np.square(pixels(a) - pixels(b)).mean(axis=2, dtype=np.float64)
    # 32px grid with boundary positions included.
    Y, X = sq.shape
    integral = np.pad(sq, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    x, y = np.meshgrid(np.unique(np.r_[0 : X - w : 32, X - w]), np.unique(np.r_[0 : Y - h : 32, Y - h]))
    total = integral[y + h, x + w] + integral[y, x] - integral[y + h, x] - integral[y, x + w]
    top = np.unravel_index(total.argmax(), total.shape)
    px, py = int(x[top]), int(y[top])
    assert np.isclose(total[top] / (w * h), sq[py : py + h, px : px + w].mean())
    return px, py


def hardframes(out, selected, glass):
    w, h = 208, 144
    with (out / "proof" / "frames.csv").open() as f:
        data = list(csv.DictReader(f))
    groups = []
    results = []
    for n, title in [("perfume", "香水"), ("phone", "手机"), ("stage", "舞台")]:
        tag = glass if n == "perfume" else selected[n]["neo"]
        rows = [r for r in data if r["scene"] == n and r["tag"] == tag]
        assert len(rows) == 13
        a = min(rows, key=lambda r: float(r["margin_detail"]))
        i = int(a["frame"])
        c = next(
            r for r in data if r["scene"] == n and r["tag"] == selected[n]["cycles"] and int(r["frame"]) == i
        )
        original, truth = old(n, i), hero(n, i)
        x, y = worst(a["path"], truth, w, h)
        entries = []
        for variant, p in [
            ("R8", original),
            (selected[n]["cycles"], c["path"]),
            (tag, a["path"]),
            ("2048", truth),
        ]:

            def region(f):
                return pixels(f)[y : y + h, x : x + w]

            rmse = float(np.sqrt(np.square(region(p) - region(truth)).mean()))
            entries.append((p, f"{title}    第 {i} 帧    误差 {rmse:.2f}"))
            results.append(
                dict(
                    scene=n,
                    frame=i,
                    variant=variant,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    rgb_rmse=rmse,
                    selected_by=tag,
                    selected_frame_detail_margin=a["margin_detail"],
                )
            )
        groups.append((x, y, entries))
    table(out / "proof" / "hardest.csv", results)
    render_crops(
        out / "hardest-200.png",
        "最难的三帧  /  哪些位置还看得出差别",
        "200%    ·    每片选 Neo 细节余量最小的帧和该帧 RGB 误差最高的窗口    ·    误差为相对参考的 RMSE 色阶",
        ["NeoBlender · 第八轮", "Cycles · 通过档", "NeoBlender · 第九轮", "Cycles · 2048 参考"],
        groups,
        w,
        h,
    )
