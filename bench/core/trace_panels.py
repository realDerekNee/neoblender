"""Reproducible figures and counter tables, no GPU access."""

import csv
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas
from PIL import Image
from product_linear import load
from trace_breakdown import SAFE, SMALL

TITLES = dict(zip((*SAFE, SMALL), ["手机", "香水", "音箱"], strict=True))
COLORS = ["#94baf7", MINT, GOLD, "#a09bb5"]


def counters(d):
    rows = []
    for file in sorted(d.glob("*/*/actual.json")):
        r = load(file)
        if "limits" not in r:
            continue
        g, s, b = r["limits"]
        rows.append(
            {
                "scene": file.parents[1].name,
                "run": file.parent.name,
                "n": r["attempts"],
                "spp": r["spp"],
                "traversal": g,
                "shadow": s,
                "bounce": b,
                "drift": r["drift"],
            }
        )
    assert rows
    save(d / "counters.csv", rows)
    real = [x for x in rows if not x["run"].startswith("positive")]
    assert all(x["traversal"] + x["shadow"] + x["bounce"] == 0 for x in real)
    print(
        d.name,
        "normal",
        sum(x["n"] for x in real),
        "positive",
        [x for x in rows if x not in real],
    )
    return rows


def tile(board, path, x, y, w):
    with Image.open(path) as img:
        assert img.width * 9 == img.height * 16
        board.paste(
            img.convert("RGB").resize((w, w * 9 // 16), Image.Resampling.LANCZOS),
            (x, y),
        )


def png(d, scene, mode):
    (file,) = (d / scene / mode).glob("*.png")
    return file


def historical(d):
    rows = list(csv.DictReader((d / "history.csv").open()))

    def get(name, spp):
        return next(
            x
            for x in rows
            if x["scene"] == SMALL
            and x["engine"] == name
            and int(x["spp"]) == spp
            and (name == "cycles" or x["config"] == "nb_quality")
        )

    board, _draw, text = canvas(1760, 685)
    text(42, 54, "音箱成片档     /     旧图重新计分", 38, FG, True)
    text(1715, 55, "eq6 回退到原路径     ·     未重跑 720p", 23, GOLD, False, "rm")
    for i, (name, r) in enumerate(
        [
            ("Cycles  ·  32 spp", get("cycles", 32)),
            ("原路径  ·  64 spp", get("classic", 64)),
            ("原路径  ·  128 spp", get("classic", 128)),
        ]
    ):
        x = 40 + 568 * i
        text(x, 126, name, 26, FG, True)
        text(x + 544, 126, f"{float(r['ms']):.0f} ms", 24, SOFT, False, "rm")
        tile(board, r["png"], x, 162, 544)
        text(x, 506, f"{float(r['psnr']):.3f} dB    SSIM {float(r['ssim']):.6f}", 23)
        text(
            x,
            550,
            f"细节 {float(r['edge_db']):.2f} dB    离群 {r['outliers']} px",
            23,
            MINT if r["pass4"] == "True" else GOLD,
            True,
        )
    text(
        40,
        633,
        "各自对照 8192 spp 参考。原路径 64 spp 的 PSNR 达标，离群像素多 7 个。四项都过线的最快实测点是 128 spp。",
        23,
        SOFT,
    )
    board.save(d / "speaker-history.png")


def breakdown(d):
    assert 0 < load(d / "lease.json")["seconds"] < 600
    rows = counters(d)
    assert sum(x["n"] for x in rows if x["scene"] == SMALL) == 1
    data = []
    for scene in (*SAFE, SMALL):
        for mode in ["old", "core", "fixed"] if scene in SAFE else ["core"]:
            profile = load(d / scene / ("profile_" + mode) / "actual.json")
            vals = profile["passes"]
            full = vals["hit"] + vals["shade"] + vals["shadow"] + vals["queue"]
            normal = {}
            delta = ""
            if scene != SMALL:
                path = d / scene / ("trace_" + mode)
                normal = load(path / "actual.json")
                a = np.fromfile(path / "linear.f32", "<f4").astype(float)
                b = np.fromfile(d / scene / "trace_core/linear.f32", "<f4").astype(
                    float
                )
                assert np.isfinite(a).all() and np.isfinite(b).all()
                delta = float(100 * np.linalg.norm(a - b) / np.linalg.norm(b))
            data.append(
                {
                    "scene": scene,
                    "mode": mode,
                    "width": profile["w"],
                    "profile_spp": profile["spp"],
                    **vals,
                    "shade_pct": round(100 * vals["shade"] / full, 3),
                    "trace_16_ms": normal.get("trace_ms", ""),
                    "raw_diff_pct": delta,
                    "drift": normal.get("drift", ""),
                }
            )
    save(d / "speed.csv", data)
    board, draw, text = canvas(1840, 1100)
    text(42, 55, "主追踪的四项开销", 43, FG, True)
    text(1790, 54, "Metal  ·  4 spp 分段计时  ·  无降噪", 24, SOFT, False, "rm")
    for i, label in enumerate(["求交", "着色", "阴影", "队列与归并"]):
        x = 575 + 205 * i
        draw.rounded_rectangle((x, 117, x + 22, 139), 4, COLORS[i])
        text(x + 34, 129, label, 22, SOFT)
    text(1790, 130, "着色占比", 22, SOFT, False, "rm")
    for i, (key, label) in enumerate(TITLES.items()):
        y = 174 + 297 * i
        draw.rounded_rectangle((34, y, 1804, y + 277), 16, PANEL)
        tile(board, png(d, key, "profile_core"), 54, y + 30, 384)
        text(472, y + 44, label, 27, FG, True)
        text(
            580,
            y + 45,
            "512 × 288   /   预热后 3 次"
            if i < 2
            else "256 × 144   /   单次验证，不作速度排名",
            21,
            SOFT,
        )
        for j, r in enumerate(x for x in data if x["scene"] == key):
            v = y + 99 + 63 * j
            text(
                472,
                v,
                {"old": "原路径", "core": "新内核", "fixed": "材质预计算与固定槽位"}[
                    r["mode"]
                ],
                20,
            )
            x = 712
            t = sum(r[k] for k in ["hit", "shade", "shadow", "queue"])
            for name, col in zip(
                ["hit", "shade", "shadow", "queue"], COLORS, strict=True
            ):
                nxt = x + 920 * r[name] / t
                draw.rectangle((round(x), v - 16, round(nxt) - 2, v + 16), fill=col)
                if nxt - x > 58:
                    text(
                        round((nxt + x) * 0.5),
                        v,
                        f"{r[name]:.2f}",
                        17,
                        "#0c1720",
                        True,
                        "mm",
                    )
                x = nxt
            text(1772, v, f"{r['shade_pct']:.1f}%", 23, MINT, True, "rm")
        if key == SMALL:
            text(
                472,
                y + 169,
                "此次只验证一次出图和计数。历史成片另见 speaker-history.png。",
                22,
                SOFT,
            )
            text(472, y + 219, "正常上限下，求交、阴影和弹射截断均为 0。", 22, MINT)
    text(
        45,
        1075,
        "占比按主追踪四项相加，段内单位为毫秒。香水另有镜面辅助图，基线 11.65 ms。分段提交会增加开销，不能外推成片耗时。",
        19,
        SOFT,
    )
    board.save(d / "compare.png")
    print((d / "speed.csv").read_text())


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "history":
        historical(root / "round66")
    elif sys.argv[2] == "profile":
        breakdown(root / "round66")
    else:
        counters(root / ("round" + sys.argv[2]))
