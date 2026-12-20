"""Contact sheets for the measured outputs. One display transform per row."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from PIL import Image
from trace_pair162 import SCENE, SEEDS, choose, glass, pm
from trace_port161 import CAPS
from trace_reference168 import covered
from trace_score161 import q
from trace_suite164 import arrays, read_film


def display(x, seed, studio=False):
    h, w, _ = x.shape
    exe = pm.work / ("agx_studio" if studio else f"agx_probe_{w}_{h}")
    if (w, h) == (360, 360) and not studio:
        exe = exe.with_stem(exe.stem + "_exposed")
    assert exe.is_file()
    with TemporaryDirectory(dir=pm.work) as td:
        linear = Path(td) / "frame.f32"
        dst = Path(td) / "rgba"
        x.astype("<f4").tofile(linear)
        ret = subprocess.run(
            [str(exe), str(linear)],
            text=True,
            capture_output=True,
            check=True,
            env=os.environ
            | {
                "NB_OFFLINE_SEED": str(seed),
                "NB_OFFLINE_RGBA": str(dst),
                "RAYON_NUM_THREADS": "1",
            },
        )
        assert list(map(int, ret.stdout.split()))[-1] == 0
        return Image.frombytes("RGBA", (w, h), dst.read_bytes()).convert("RGB")


def resized(im, w):
    return im.resize((w, round(im.height * w / im.width)), Image.Resampling.LANCZOS)


def phone(root, paired=False):
    d = root / "round161"
    tag = "timed-" + ("t55" if paired else choose(root))
    rows = read(d / "quality.csv")
    if tag == "timed-fast" and not any(r["speed"] for r in read(d / "exact.csv")):
        tag = "timed-t12"
    out, _, txt = canvas(2080, 1506)
    txt(32, 43, "手机    /    用同一张 Cycles 8192 线性图逐颗验噪声", 35, FG, True)
    txt(2044, 44, "等曝光 AgX    ·    完整画幅与镜头局部", 23, SOFT, False, "rm")
    ref = q.load(d / "common.npy")
    opts = ["cycles", "timed-fast", tag]
    names = ["Cycles 128", "Neo  /  原档 0.085", f"Neo  /  {CAPS[tag[6:]][1]}"]
    for i, s in enumerate(SEEDS):
        base = 95 + 455 * i
        for j, t in enumerate(opts):
            x = 32 + 678 * j
            r = next(v for v in rows if v["tag"] == t and int(v["seed"]) == s)
            a = q.load(
                (d / f"cycles/{SCENE}_{s}.f32")
                if j == 0
                else d / f"{t}-{s}/linear.f32",
                ref.shape,
            )
            im = display(a, s, True)
            txt(x, base + 8, names[j] + f"     {float(r['ms']):.1f} ms", 25, FG, True)
            txt(x + 646, base + 8, str(s), 21, SOFT, False, "rm")
            out.paste(resized(im, 432), (x, base + 34))
            crop = im.crop((488, 71, 664, 247))
            out.paste(
                crop.resize((212, 212), Image.Resampling.NEAREST), (x + 440, base + 48)
            )
            y = base + 308
            txt(
                x,
                y,
                f"噪声  {float(r['noise']):.3f}%",
                23,
                MINT if r["pass"] == "True" else GOLD,
                True,
            )
            txt(
                x + 240,
                y,
                f"均值  {float(r['energy']):+.3f}%     最差通道  {float(r['rgb']):.3f}%",
                20,
                SOFT,
            )
            delta = np.abs(a - ref)
            crop = Image.fromarray(np.uint8(np.clip(delta * 10 * 255, 0, 255))).crop(
                (420, 79, 860, 151)
            )
            out.paste(crop, (x, base + 341))
            txt(x + 463, base + 376, "线性绝对差 ×10", 20, SOFT)
    txt(
        32,
        1478,
        "每列取同一颗种子的最后一张热帧。差图保留局部结构与偏差，评分只减全图 RGB 均值。",
        21,
        SOFT,
    )
    out.save(d / ("matched.png" if paired else "phone.png"))
    if paired:
        return
    s = SEEDS[0]
    full, _, text = canvas(2584, 1510)
    cells = [
        (ref, "Cycles 8192"),
        (q.load(d / f"cycles/{SCENE}_{s}.f32", ref.shape), "Cycles 128"),
        (q.load(d / f"timed-fast-{s}/linear.f32", ref.shape), "Neo 0.085"),
        (q.load(d / f"{tag}-{s}/linear.f32", ref.shape), "Neo " + CAPS[tag[6:]][1]),
    ]
    for i, (x, label) in enumerate(cells):
        w = 8 + 1288 * (i % 2)
        h = 32 + 752 * (i // 2)
        text(w + 10, h - 16, label, 20, FG)
        full.paste(display(x, s, True), (w, h))
    full.save(d / "native.png")


def four(root):
    d = root / "round162"
    rows = read(d / "cases.csv")
    layers = []
    for k, label in [
        (SCENE, "手机"),
        (glass.SCENE, "香水"),
        ("classroom", "教室"),
        ("monster", "Monster"),
    ]:
        if k == glass.SCENE and not covered(root):
            # Two explicitly labelled controls, never an unrelated transport film.
            cys = [root / f"round128/cycles/{k}_{s}.f32" for s in glass.SEEDS]
            ref = q.load(cys[1], (720, 1280, 3))
            first_label = f"128 · 对照 {glass.SEEDS[1]}"
        else:
            ref, cys = arrays(root, k)
            first_label = "8192" if k in (SCENE, glass.SCENE) else "512 降采样"
        a, b = sorted(
            [x for x in rows if x["scene"] == k and x["pair"] == "0"],
            key=lambda r: r["arm"],
        )
        imgs = []
        for x in (
            ref,
            *[read_film(f, ref.shape) for f in (cys[0], a["file"], b["file"])],
        ):
            imgs.append(display(x, int(a["seed"]), k in (SCENE, glass.SCENE)))
        layers.append((label, a, b, imgs, cys[0].stem.split("_")[-1], first_label))
        if k == glass.SCENE:
            plate, _, t = canvas(2080, 916)
            t(28, 48, "香水    /    瓶底矩形与倒影右侧亮线", 34, FG, True)
            for i, (im, txt) in enumerate(
                zip(
                    imgs,
                    [
                        "Cycles " + first_label,
                        f"Cycles 128 · {glass.SEEDS[0]}",
                        "Neo  A",
                        "Neo  B",
                    ],
                    strict=True,
                )
            ):
                x = 24 + i * 514
                t(x, 108, txt, 24, MINT)
                plate.paste(resized(im, 490), (x, 138))
                plate.paste(
                    im.crop((606, 383, 690, 477)).resize(
                        (372, 416), Image.Resampling.NEAREST
                    ),
                    (x, 435),
                )
                plate.paste(
                    im.crop((743, 581, 780, 720)).resize(
                        (111, 417), Image.Resampling.NEAREST
                    ),
                    (x + 379, 435),
                )
            t(
                28,
                887,
                "A 关闭两项    ·    B 四维取样与反射半球裁剪    ·    两边均启用倒影重建和保边补采",
                21,
                SOFT,
            )
            plate.save(d / "glass.png")
    fig, _, t = canvas(2160, 1538)
    t(36, 46, "逐景核对    /    A 关闭两项，B 同时开启", 38, FG, True)
    for i, context in enumerate(
        ["参考或独立对照", "Cycles 128", "A  对照", "B  四维与半球"]
    ):
        t(36 + i * 529, 108, context, 24, MINT, True)
    for j, (label, a, b, images, control, first_label) in enumerate(layers):
        y = 147 + j * 343
        for i, x in enumerate(images):
            left = 36 + i * 529
            scaled = resized(x, 508 if x.width > x.height else 286)
            fig.paste(scaled, (left + (508 - scaled.width) // 2, y))
            line = [
                label + "    /    " + first_label,
                ("Metal" if j < 2 else "CPU") + "    /    " + control,
                str(a["seed"])
                + "    /    "
                + {
                    "archive160": "R160 · 32 spp",
                    "rejected": "作废票留图",
                    "measured": f"{float(a['ms']):.2f} ms",
                }[a.get("source", "measured")],
                str(b["seed"])
                + "    /    "
                + {
                    "archive160": "R160 · 32 spp",
                    "rejected": "作废票留图",
                    "measured": f"{float(b['ms']):.2f} ms",
                }[b.get("source", "measured")],
            ][i]
            t(left, y + 310, line, 22, SOFT)
    fig.save(d / "paired.png")


def project(root, n):
    d = root / f"round{n}"
    items = read(d / "cases.csv")
    both = (d / "cycles/32-17431.png").is_file()
    panel, _, t = canvas(2124, 1510)
    active = n == 163
    t(
        32,
        51,
        (
            "Spring    /    完整工程合成输出"
            if active
            else "Junk Shop    /    完整工程原始输出"
        ),
        36,
        FG,
        True,
    )
    t(
        2090,
        51,
        "保留相机、材质图、实例、细分、毛发与原工程合成"
        if active
        else "原工程关闭合成，读取 Combined 线性结果",
        22,
        MINT,
        False,
        "rm",
    )
    for row in range(3):
        a, b = sorted(
            [x for x in items if x["pair"] == str(row)], key=lambda x: x["arm"]
        )
        paths = [Path(x["file"]).with_suffix(".png") for x in [a, b]]
        y = 106 + row * 466
        if both:
            paths.insert(0, d / "cycles/32-17431.png")
        for j, path in enumerate(paths):
            x = 32 + j * 699
            it = [a, b][j - int(both)]
            label = (
                "Cycles 32    /    17431"
                if both and j == 0
                else f"{it['arm']}    /    {it['seed']}    /    {float(it['ms']):.1f} ms"
            )
            t(x, y + 14, label, 24, FG, True)
            with Image.open(path) as p:
                assert p.height == 1080
                panel.paste(resized(p, 668), (x, y + 49))
    panel.save(d / "project.png")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    n = int(sys.argv[2])
    if n == 161:
        phone(root)
        phone(root, True)
    elif n == 162:
        four(root)
    else:
        project(root, n)
