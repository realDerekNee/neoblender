"""Audit each pair against its own control and a separate shader build."""

import sys
from pathlib import Path
from statistics import median

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, MINT, SOFT, canvas
from PIL import Image
from product_linear import load
from trace_closeup import stat
from trace_production_r8 import LOCAL, SCENES, SEEDS, WIDTH
from trace_room_grid import build, img, view


def compare(root):
    d = root / "round158"
    changes = []
    pairs = []
    pic, _, txt = canvas(1568, 1030)
    txt(27, 40, "提前终止   /   改变采样顺序的影响", 30, FG, True)
    txt(
        27,
        88,
        "32 spp，种子 1877。左边是同批成片，右边是提前与后判的原始 RGB 差异位置，橙点表示该像素至少一个通道不同。",
        19,
        SOFT,
    )
    for k in SCENES:
        w = WIDTH[k]
        for s in SEEDS:
            paths = {}
            times = {}
            for n, mode in [
                (149, "late"),
                (149, "early"),
                (158, "base"),
                (158, "early"),
            ]:
                tag = f"r149_{mode}_{s}" if n == 149 else f"r158_ref{mode}_{s}"
                dirpath = root / f"round{n}" / k / tag
                a = load(dirpath / "actual.json")
                paths[n, mode] = LOCAL / k / tag
                for name in ("linear", "raw"):
                    assert a[name] == pm.digest(paths[n, mode].with_suffix("." + name))
                if n == 158:
                    for key in ("trace_ms", "ms"):
                        times[f"{mode}_{key}"] = median(a[key][1:-1])
            pairs.append({"scene": k, "seed": s, **times})
            for stage in ("raw", "linear"):
                images = {
                    key: img(p.with_suffix("." + stage), w) for key, p in paths.items()
                }
                for name, u, v in [
                    ("original", (149, "early"), (149, "late")),
                    ("ordered", (158, "early"), (158, "base")),
                    ("control", (158, "base"), (149, "late")),
                    ("cross", (158, "early"), (149, "late")),
                ]:
                    x, y = images[u], images[v]
                    changed = (x != y).any(axis=2)
                    bias, err = stat(x, y)
                    changes.append(
                        {
                            "scene": k,
                            "seed": s,
                            "stage": stage,
                            "pair": name,
                            "changed": int(changed.sum()),
                            "bias": bias,
                            "nrmse": err,
                            "identical": pm.digest(paths[u].with_suffix("." + stage))
                            == pm.digest(paths[v].with_suffix("." + stage)),
                        }
                    )
                    if s == 1877 and stage == "raw" and name in ("original", "ordered"):
                        row = 0 if k == "classroom" else 1
                        left = 762 if name == "original" else 1165
                        top = 149 + row * 449
                        if name == "original":
                            base = view(
                                build(
                                    False,
                                    (w, 360),
                                    exposure=load(LOCAL / k / "scene.json")["exposure"],
                                ),
                                paths[158, "early"].with_suffix(".linear"),
                                w,
                            )
                            assert base.size == (w, 360)
                            x0 = 30 + (640 - w) // 2
                            pic.paste(base, (x0, top + 21))
                            txt(
                                30,
                                top - 9,
                                ("教室" if row == 0 else "Monster")
                                + "    /    本次提前终止输出",
                                21,
                                MINT,
                                True,
                            )
                            txt(
                                30,
                                top + 405,
                                f"后判追踪 {times['base_trace_ms']:.2f} ms    提前追踪 {times['early_trace_ms']:.2f} ms",
                                19,
                                FG,
                            )
                        rgb = np.full((360, w, 3), [26, 42, 58], dtype=np.uint8)
                        rgb[changed] = [255, 170, 81]
                        tile = Image.fromarray(rgb)
                        if w > 360:
                            tile.thumbnail((360, 360), Image.Resampling.NEAREST)
                        pic.paste(tile, (left, top + 21 + (360 - tile.height) // 2))
                        txt(
                            left,
                            top - 9,
                            "原提前顺序" if name == "original" else "保留随机维度",
                            21,
                            FG,
                            True,
                        )
                        txt(
                            left,
                            top + 405,
                            f"{int(changed.sum())} / {w * 360} 像素不同",
                            19,
                            SOFT,
                        )
    save(d / "paired.csv", pairs)
    save(d / "hashes.csv", changes)
    pic.save(d / "ordered.png")
    for k in SCENES:
        subset = [p for p in pairs if p["scene"] == k]
        print(k, {key: round(median(p[key] for p in subset), 3) for key in times})
        for name in ("ordered", "control", "cross"):
            print(
                name,
                [
                    q["changed"]
                    for q in changes
                    if q["scene"] == k and q["pair"] == name
                ],
            )


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve())
