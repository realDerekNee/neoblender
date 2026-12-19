"""Score each engine against itself. Compare its reference separately to the other engine."""

import argparse
import csv
import json
import math
import statistics as stats
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter

ROOT = Path("target/production")
SCENES = {
    "classroom": "Classroom",
    "monster": "Monster Under the Bed",
    "flat": "Italian Flat",
    "fur": "Animal Fur",
}


def quality(a, b):
    x, y = [np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0 for im in (a, b)]
    if x.shape != y.shape:
        raise ValueError("film mismatch")

    def mean(t):
        return uniform_filter(t, (7, 7, 1))

    def psnr(sq):
        return -10 * math.log10(max(float(np.mean(sq)), 1e-16))

    mx, my = mean(x), mean(y)
    xx, yy, xy = [v * 49 / 48 for v in (mean(x * x) - mx * mx, mean(y * y) - my * my, mean(x * y) - mx * my)]
    sim = (2 * mx * my + 0.01**2) * (2 * xy + 0.03**2) / ((mx * mx + my * my + 0.01**2) * (xx + yy + 0.03**2))
    err = (x - y) ** 2
    energy = np.mean((y - my) ** 2, axis=2)
    hi = energy >= np.quantile(energy, 0.9)
    return np.array([psnr(err), sim[3:-3, 3:-3].mean(), psnr(err[hi])])


def read(path):
    return json.loads(path.read_text())


def sheet(path, rows, title, heads):
    font = "/System/Library/Fonts/Hiragino Sans GB.ttc"

    scale = max(1, rows[0][1][0][0].height // 180)

    def text(x, y, label, size=17, fg="#e6ebf3", bold=False):
        draw.text(
            (x * scale, y * scale),
            label,
            fill=fg,
            font=ImageFont.truetype(font, size * scale, index=int(bold)),
        )

    w = max(im.width for _, cols in rows for im, _ in cols)
    h = rows[0][1][0][0].height // scale
    w = (w + scale - 1) // scale
    count = len(heads)
    board = Image.new(
        "RGB", ((48 + (w + 14) * count) * scale, (101 + len(rows) * (h + 79) + 36) * scale), "#12181f"
    )
    draw = ImageDraw.Draw(board)
    text(24, 13, title, 26, bold=True)
    for j, head in enumerate(heads):
        text(24 + j * (w + 14), 61, head, 18, "#64dfc0" if j == 0 else "#bdccdf", True)
    for i, (name, cols) in enumerate(rows):
        y = 97 + i * (h + 79)
        text(24, y - 1, name, 16, "#b4c1ce")
        for j, (im, label) in enumerate(cols):
            x = 24 + j * (w + 14)
            assert im.height == h * scale
            board.paste(im, (x * scale + (w * scale - im.width) // 2, (y + 28) * scale))
            size = 15
            while size > 8 and ImageFont.truetype(font, size * scale).getlength(label) > (w - 4) * scale:
                size -= 1
            text(x, y + h + 32, label, size)
    text(
        24,
        board.height // scale - 32,
        "M5 Max    /    Metal    /    AgX    /    热帧中位数    /    原图 1:1，质量分数各对自己的参考",
        15,
        "#a3b7c4",
    )
    board.save(path)


def score(tag, ref, dest):
    dest.mkdir(exist_ok=True, parents=True)
    records, panels, comparisons = [], [], []
    for name, title in SCENES.items():
        root = ROOT / name
        cycles = root / tag if (root / tag / "cycles_32.json").exists() else root / "r1"
        homes = {"cycles": cycles, "neo": root / tag}
        for e, folder in homes.items():
            evidence = read(folder / f"{e}_{ref}r.json")
            if (
                not evidence["ref"]
                or evidence["spp"] * evidence.get("chunks", 1) != ref
                or evidence.get("denoise", False)
            ):
                raise ValueError(f"invalid reference in {folder}")
            if "seeds" in evidence and len(set(evidence["seeds"])) != evidence["chunks"]:
                raise ValueError(f"repeated reference in {folder}")
        refs = {e: Image.open(d / f"{e}_{ref}r.png") for e, d in homes.items()}
        cross = quality(refs["neo"], refs["cycles"])
        scores = {}
        for e, folder in homes.items():
            for file in sorted(folder.glob(e + "_*.json")):
                data = read(file)
                if data["ref"] or len(data["ms"]) < 4:
                    continue
                img = Image.open(file.with_suffix(".png"))
                if data["height"] != refs[e].height or img.size != refs[e].size or data["seed"] == 117:
                    raise ValueError(file)
                q = quality(img, refs[e])
                m = stats.median(data["ms"][1:])
                scores[e, data["spp"]] = (img, q, m, data)
        if any((e, 32) not in scores for e in homes):
            raise ValueError(f"missing 32-sample measurements for {name}")
        gate = scores["cycles", 32][1]
        best = {}
        for (e, spp), (img, q, m, data) in scores.items():
            ok = bool(np.all(q >= gate))
            if ok and (e not in best or m < best[e][1]):
                best[e] = (spp, m)
            records.append(
                dict(
                    scene=name,
                    engine=e,
                    width=img.width,
                    height=img.height,
                    spp=spp,
                    ref_spp=ref,
                    seed=data["seed"],
                    first_ms=data["ms"][0],
                    warm_ms=m,
                    psnr=q[0],
                    ssim=q[1],
                    detail=q[2],
                    meets_self_threshold=ok,
                    ref_pair_psnr=cross[0],
                    ref_pair_ssim=cross[1],
                    times=data["ms"],
                    denoiser=data.get("denoiser", "OIDN"),
                    load_ms=data.get("load_ms", ""),
                )
            )
        print(name, "ref gap", cross.round(4), "gate", gate.round(4), "qualified", best)
        # Show the cheapest measured self-qualified setting. Even if the
        # individual noise targets match, cross-engine fidelity can still fail.
        chosen = []
        for e in ["neo", "cycles"]:
            if e in best:
                n = best[e][0]
            else:
                n = max(s for engine, s in scores if engine == e)
            im, q, ms, _ = scores[e, n]
            flag = "" if e in best else "  未达标"
            chosen.append((im, f"{n} spp · {ms:.1f} ms · {q[0]:.2f} dB{flag}"))
        a, b = [np.asarray(x.convert("RGB"), np.int16) for x in (refs["neo"], refs["cycles"])]
        delta = Image.fromarray(np.minimum(255, np.abs(a - b) * 3).astype("uint8"))
        chosen.append((delta, "两引擎参考图 RGB 绝对差 ×3"))
        caption = f"{title}    ·    参考图 SSIM {cross[1]:.4f}"
        if "neo" in best:
            caption += f"      自身收敛耗时比  {best['cycles'][1] / best['neo'][1]:.2f}×"
        comparisons.append((caption, chosen))
        cols = []
        for e in ["neo", "cycles"]:
            img, q, m, _ = scores[e, 32]
            cols.append((img, f"{m:.1f} ms   ·   {q[0]:.2f} dB   ·   {q[1]:.4f}"))
        cols.extend(
            [(refs["neo"], f"NeoBlender   /   {ref} spp"), (refs["cycles"], f"Cycles   /   {ref} spp")]
        )
        panels.append(
            (
                f"{title}    ·    {img.width} × {img.height}        两张参考图之间  {cross[0]:.2f} dB    SSIM {cross[1]:.4f}",
                cols,
            )
        )
    with (dest / f"{tag}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    sheet(
        dest / f"{tag}-gate.png",
        comparisons,
        f"第 {tag[1:]} 轮   /   各自收敛门槛与画面差异",
        ["NeoBlender    最快通过或最高采样", "Cycles    最快通过", "亮处表示差异较大"],
    )
    sheet(
        dest / f"{tag}.png",
        panels,
        f"NeoBlender    /    第 {tag[1:]} 轮    ·    同采样对照与独立参考",
        ["NeoBlender    32 spp", "Cycles    32 spp", "NeoBlender    参考", "Cycles    参考"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("round")
    p.add_argument("reference", type=int)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    score(args.round, args.reference, args.out)
