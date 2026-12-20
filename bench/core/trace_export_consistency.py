"""The prepared runner writes a preview from frame 0 and linear floats on its final run.
Apply the exact display transform to the last run before checking repeat stability.
"""

import sys
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_volume_proxy as proxy
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, canvas
from PIL import Image
from product_linear import load
from trace_production_r8 import LOCAL
from trace_room_grid import build, view


def compare(root, rounds):
    exes = {}
    for n in rounds:
        d = root / f"round{n}"
        data = []
        for k in ("classroom", "monster", "spring", "junk"):
            for record in sorted((d / k).glob("*/actual.json")):
                r = load(record)
                assert r["agx_exact"] and r["height"] == 360
                name = record.parent.name
                w = r["width"]
                key = (w, r["exposure"])
                if key not in exes:
                    exes[key] = build(False, (w, 360), exposure=r["exposure"])
                p = LOCAL / (proxy.NAME if name.startswith(proxy.PREFIX) else k) / name
                linear = p.with_suffix(".linear")
                assert pm.digest(linear) == r["linear"]
                display = view(exes[key], linear, w)
                rendered = Image.open(p.with_suffix(".png")).convert("RGB")
                delta = abs(np.asarray(display).astype(int) - np.asarray(rendered))
                data.append(
                    {
                        "scene": k,
                        "tag": name,
                        "first": pm.digest(p.with_suffix(".png")),
                        "final_linear": r["linear"],
                        "changed_pixels": int((delta != 0).any(2).sum()),
                        "max_diff": int(delta.max()),
                        "mean_absolute": float(delta.mean()),
                        "top_80_share": float(
                            np.square(delta[:80]).sum() / max(1, np.square(delta).sum())
                        ),
                    }
                )
                if n == 155 and k == "classroom" and name.startswith("r155_refbase_"):
                    first = rendered
                    final = display
                if n == 155 and k == "classroom" and name.startswith("r155_refend_"):
                    end = display
        save(d / "repeats.csv", data)
        bad = [
            (a["tag"], a["changed_pixels"], a["max_diff"])
            for a in data
            if a["changed_pixels"]
        ]
        print(n, len(data), len(bad), bad[:5], flush=True)
        if n == 155:
            pic, _, text = canvas(2008, 550)
            text(22, 44, "教室    /    8 spp 空对照复核", 32, FG, True)
            text(1984, 44, "相同输入、种子与设置    /    AgX", 21, FG, False, "rm")
            for i, (tile, label) in enumerate(
                zip(
                    (first, final, end),
                    (
                        "首次对照 · 预热 PNG",
                        "首次对照 · 末帧线性图",
                        "末次对照 · 末帧线性图",
                    ),
                    strict=True,
                )
            ):
                text(22 + 662 * i, 104, label, 21, GOLD if i == 1 else MINT)
                pic.paste(tile, (22 + 662 * i, 138))
            text(
                22,
                525,
                "原尺寸显示。预热 PNG 不能代表实际导出的线性帧，本组不用于认定任何提速。",
                18,
                FG,
            )
            pic.save(d / "repeat.png")


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve(), [int(i) for i in sys.argv[2:]])
