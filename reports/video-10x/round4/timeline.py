"""Trace decisions across all 240 frames, including the rendering segment boundaries."""

import json
import numpy as np
from PIL import Image, ImageDraw
from review import rows, here, label, BG, GREY, TEAL, GOLD, WHITE
from measure import csvout


def chart():
    report = []
    page = Image.new("RGB", (1680, 1140), BG)
    d = ImageDraw.Draw(page)
    label(d, (38, 44), "NEOBLENDER", 26, WHITE, bold=True, mono=True)
    label(d, (277, 42), "补样范围与逐帧稳定性", 28, WHITE, bold=True)
    label(d, (1642, 42), "240 FRAMES   /   24 FPS   /   1080p", 19, GREY, mono=True, right=True)
    d.line((38, 80, 1642, 80), "#394756", 2)
    for j, (scene, title) in enumerate(
        [("monster", "床下怪物"), ("duo", "双漆球"), ("blind", "Race Spaceship")]
    ):
        y = 120 + 315 * j
        result = json.loads((here / (scene + "-result.json")).read_text())
        surveys = [r for r in rows(scene + "-surveys.csv") if r["file"] in result["segments"]]
        surveys.sort(key=lambda r: int(r["frame"]))
        assert [int(r["frame"]) for r in surveys] == list(range(240))
        area = np.array([float(r["pixels"]) / 20736 for r in surveys])
        trace = rows(scene + "-sequence.csv")
        seq = np.array([float(r["dt"]) for r in trace if r["method"] == "new" and r["dt"]])
        assert len(seq) == 239
        peak = int(seq.argmax()) + 1
        label(d, (38, y), title, 23, WHITE, bold=True)
        label(d, (350, y), f"补样均值   {area.mean():.2f}%      最高   {area.max():.2f}%", 20, TEAL)
        label(
            d,
            (953, y),
            f"亮度残差变化   {seq.mean():.3f}      峰值   {seq.max():.3f}  ·  F{peak:03}",
            20,
            GOLD,
        )

        def x(i):
            return 114 + round(i * 1510 / 239)

        for i in [0, 60, 120, 180, 239]:
            d.line((x(i), y + 40, x(i), y + 244), "#40515f", 2)
            label(d, (x(i) - 23, y + 265), f"F{i:03}", 17, GREY, mono=True)
        for q, data, col, high in [
            (0, area, TEAL, max(10, 5 * np.ceil(area.max() / 5))),
            (1, seq, GOLD, max(0.5, 0.5 * np.ceil(seq.max() * 2))),
        ]:
            yy = y + 40 + 110 * q
            for delta in [0, 94]:
                d.line((114, yy + delta, 1624, yy + delta), "#304350", 2)
            label(d, (95, yy), f"{high:g}" + ("" if q else "%"), 17, GREY, mono=True, right=True)
            label(d, (95, yy + 94), "0", 17, GREY, mono=True, right=True)
            pts = [(x(i + q), int(yy + 94 - val * 94 / high)) for i, val in enumerate(data)]
            d.line(pts, fill=col, width=3)
        report.append(
            dict(
                scene=scene,
                area_mean=area.mean(),
                area_max=area.max(),
                min=seq.min(),
                avg=seq.mean(),
                p95=np.percentile(seq, 95),
                maximum=seq.max(),
                frame=peak,
            )
        )
    label(
        d,
        (38, 1086),
        "上排为补样像素占比，含过渡边缘和重叠处。下排为相邻两帧相对原版的亮度残差变化，按 8 位灰阶计算。",
        20,
        GREY,
    )
    label(
        d,
        (38, 1118),
        "竖线标出每 60 帧的分段边界。各镜头量程不同。独立 256 spp 参考只参与抽帧评分。",
        18,
        GREY,
    )
    page.save(here / "timeline.png")
    csvout(here / "timeline.csv", report)


if __name__ == "__main__":
    chart()
