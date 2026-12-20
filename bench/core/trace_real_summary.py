"""Generate per-bounce comparisons from CPU event counts only, not timing estimates."""

import json
import sys
from pathlib import Path

from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
from product_linear import image, tile
from product_metal import digest
from trace_real_hops import BUILD, SCENES, SEEDS, SPP

SETUPS = ("reasons", "flat", "direct", "flatdirect", "height", "heightplain")


def analyze(d):
    data = []
    for version in SETUPS:
        table = read(d / version / "totals.csv")
        hops = read(d / version / "hops.csv")
        for scene in SCENES:
            meta = json.loads((d / version / (scene + ".json")).read_text())
            assert meta["seed"] == SEEDS and meta["spp"] == SPP
            for source in ("reasons", "corrected"):
                assert (
                    meta["files"]
                    == json.loads((d / source / (scene + ".json")).read_text())["files"]
                )

            def selected(source, mode, sc=scene):
                return [r for r in source if r["scene"] == sc and r["variant"] == mode]

            u, v = (selected(table, k) for k in ("control", "early"))
            assert len(u) == len(v) == len(SEEDS)
            for a, b in zip(u, v, strict=True):
                assert a["seed"] == b["seed"] and a["rgb_sha256"] == b["rgb_sha256"]
                assert all(
                    a[k] == b[k]
                    for k in [
                        "queries",
                        "hits",
                        "alpha",
                        "shadow",
                        "nee",
                        "skipped_rr",
                        "skipped_depth",
                        "rejected_sample",
                        "sampled_bsdf",
                    ]
                )

            def total(rows, k):
                return sum(int(r.get(k, 0)) for r in rows)

            def fetch(rows):
                return total(rows, "map_reads") + total(rows, "height_fetches")

            primary = [r for r in selected(hops, "control") if int(r["hop"]) == 0]
            t = total(u, "paths")
            assert total(primary, "queries") == t
            values = {
                "scene": scene,
                "setup": version,
                "paths": t,
                "queries": total(u, "queries"),
                "per_path": total(u, "queries") / t,
                "materials": total(u, "materials"),
                "kept": total(v, "materials"),
                "closures": total(u, "closures"),
                "closures_kept": total(v, "closures"),
                "texture_calls": fetch(u),
                "kept_calls": fetch(v),
                "shadow": total(u, "shadow"),
                "source_sss": total(u, "source_sss"),
                "sss_kept": total(v, "closures_sss"),
                "first_bsdf": total(primary, "sampled_bsdf"),
                "first_rejected": total(primary, "rejected_sample"),
                "first_fold": total(primary, "reject_fold"),
                "first_geo": total(primary, "reject_geo"),
                "first_plain_valid": total(primary, "reject_plain_valid"),
                "rr": total(u, "skipped_rr"),
                "depth": total(u, "skipped_depth"),
            }
            for base, keep in [("materials", "kept"), ("texture_calls", "kept_calls")]:
                values[base + "_pct"] = 100 * (1 - values[keep] / values[base])
            data.append(values)
    save(d / "summary.csv", data)
    return data


def draw(d):
    data = analyze(d)
    im, dr, label = canvas(1680, 1090)
    label(45, 53, "真实场景    /    终止判断前移，能少算多少材质", 38, FG, True)
    label(1633, 56, "R8    ·    CPU 逐路径对拍", 25, MINT, True, "rm")
    label(
        45,
        112,
        "相同光线、相同随机数    ·    各 3 颗种子，每像素 8 条路径    ·    图像为 CPU 诊断小图，未降噪",
        23,
        SOFT,
    )
    for i, (name, (w, h, _)) in enumerate(SCENES.items()):
        top = 161 + 420 * i
        dr.rounded_rectangle((39, top, 1641, top + 394), 14, PANEL)
        title = ["Monster", "Classroom"][i]
        label(65, top + 49, title, 31, FG, True)
        # Last validated fixture. No exposure fitting for the two shots.
        version = "heightplain"
        meta = next(
            r
            for r in read(d / version / "totals.csv")
            if r["scene"] == name and r["seed"] == "42" and r["variant"] == "control"
        )
        source = BUILD / f"{name}-42.f32"
        assert digest(source) == meta["rgb_sha256"]
        im.paste(tile(image(source, w, h), w, h), (251 - w // 2, top + 204 - h // 2))
        label(65, top + 355, f"{w} × {h}    ·    种子 42", 21, SOFT)
        for j, mode in enumerate(["height", "heightplain"]):
            r = next(r for r in data if r["scene"] == name and r["setup"] == mode)
            x = 458 + j * 597
            label(
                x,
                top + 49,
                ["高度图修正", "高度图修正，另关镜面引导"][j],
                24,
                MINT if not j else GOLD,
                True,
            )
            label(x, top + 95, f"每路径 {r['per_path']:.3f} 次求交查询", 21, SOFT)
            for k, (title, key, other) in enumerate(
                [
                    ("材质求值", "materials", "kept"),
                    ("纹理读取", "texture_calls", "kept_calls"),
                ]
            ):
                y = top + 146 + k * 112
                label(x, y, title, 22, FG)
                label(
                    x + 512,
                    y,
                    f"{r[key] / 10000:.1f} → {r[other] / 10000:.1f} 万次",
                    22,
                    SOFT,
                    anchor="rm",
                )
                dr.rectangle((x, y + 32, x + 374, y + 58), fill="#56657a")
                dr.rectangle(
                    (x, y + 32, x + 374 * r[other] / r[key], y + 58),
                    fill=MINT if not j else GOLD,
                )
                label(
                    x + 512,
                    y + 45,
                    f"-{r[key + '_pct']:.2f}%",
                    23,
                    FG,
                    True,
                    anchor="rm",
                )
            label(
                x,
                top + 352,
                f"跳过 {r['materials'] - r['kept']:,} 次表面求值",
                20,
                SOFT,
            )
    label(
        45,
        1048,
        "每组内逐样本对比线性颜色、反照率和法线。两组引导策略独立，图片仅显示右组。工作量变化不能直接折算为 GPU 加速。",
        21,
        SOFT,
    )
    im.save(d / "events.png")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
