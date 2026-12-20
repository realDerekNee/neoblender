"""Measure rising and falling edges on the unmodified linear and AgX frames."""

import json

import numpy as np
from PIL import Image
from run import out, work
from scipy.ndimage import uniform_filter1d
from score import csvfile, load
from sheets import gold, muted, sheet, teal, text

root = out / "glass" / "edge"
Y = np.array([0.2126, 0.7152, 0.0722])
tags = ("A", "B", "ref")
seeds = (42, 171, 353)
samples = tuple(tags) + tuple(f"{kind}{seed}" for kind in ("raw", "oidn") for seed in seeds)


def tag(seed, raw):
    previous = "cascade.vmap13.f.k32768.s5.n704.j1.h5" + (".u" if raw else "") + "-3072-" + str(seed)
    if (out / "transport" / previous / "water" / "water_3072spp.png").exists():
        return previous
    return previous.replace(".vmap13", "")


def get_images(linear):
    a = []
    for key, folder in zip(tags, ("reference/water", "transport/independent/water", None)):
        if folder:
            assert np.array_equal(load(root / (key + ".png")), load(out / folder / "ref.png"))
        a.append(np.load(root / (key + ".npy")) if linear else load(root / (key + ".png")))
    if linear:
        np.testing.assert_allclose((a[0] + a[1]) * 0.5, a[2], rtol=2.0e-7)
    for raw in (True,) if linear else (True, False):
        for seed in seeds:
            t = tag(seed, raw)
            if linear:
                a.append(
                    np.fromfile(
                        work / ("water-transport-" + t + ".aov"), "<f4", offset=8, count=360 * 640 * 3
                    ).reshape(360, 640, 3)
                )
            else:
                a.append(load(out / "transport" / t / "water" / "water_3072spp.png"))
    names = list(samples[: len(a)])
    for path in sorted((out / "glass/640/water").glob("*/results.json")):
        for r in json.loads(path.read_text()):
            code = r["tag"] + "@" + str(r["spp"])
            if linear:
                if r["flags"]["DENOISE"] or not (path.parent / "frame.aov").exists():
                    continue
                with (path.parent / "frame.aov").open("rb") as raw:
                    assert tuple(np.fromfile(raw, "<u4", count=2)) == (640, 360)
                    img = np.fromfile(raw, "<f4", count=360 * 640 * 3).reshape(360, 640, 3)
            else:
                img = load(r["png"])
            a.append(img)
            names.append(code)
    return np.asarray(a) @ Y, names


def cross(v, t, peak, sign):
    # First crossing looking out from the peak, with subpixel interpolation.
    k = peak
    while 0 <= k + sign < len(v) and v[k + sign] >= t:
        k += sign
    if not (0 <= k + sign < len(v)):
        return float("nan")
    return k + sign * (v[k] - t) / (v[k] - v[k + sign])


def profile_samples(frames, names, linear, factor):
    rows = []
    profiles = {}
    rad = 37 * factor
    scale = np.sqrt(1.25)
    half = (7 * factor) // 2
    for col in range(354, 425):
        x = col * factor + factor // 2
        cy = round(292 + (col - 378) * 0.47) * factor + factor // 2
        y = np.arange(cy - rad, cy + rad + 1)
        # Average along the streak, with the same footprint for each method.
        raw = np.mean([frames[:, y + j, x + 2 * j] for j in range(-half, half + 1)], axis=0)
        filt = uniform_filter1d(raw, size=3 * factor, axis=1, mode="nearest")
        profiles[x] = filt
        for i, v in enumerate(filt):
            peak = np.argmax(v)
            for name, side in (("upper", -1), ("lower", 1)):
                floor = (v[: 5 * factor] if side < 0 else v[-5 * factor :]).mean()
                signal = v[peak] - floor
                u = (v - floor) / signal
                a, b, c = [cross(u, t, peak, side) for t in (0.1, 0.5, 0.9)]
                # Maximum centred two-pixel contrast on this flank. Include
                # the entire flank so the estimate is independent of crossings.
                region = u[: peak + 1] if side < 0 else u[peak:]
                slope = np.max(abs(region[2:] - region[:-2])) * 0.5 * scale
                rows.append(
                    {
                        "space": "linear" if linear else "AgX",
                        "frame": names[i],
                        "x": x,
                        "side": name,
                        "edge10_90": abs(c - a) / scale,
                        "half_pos": (cy + b - rad) / scale,
                        "max_slope": slope,
                        "peak": v[peak],
                    }
                )
    return rows, profiles


def check_hd():
    """HD crossings use native pixels. Only the auxiliary physical-scale
    contrast diagnostic projects a 3x3 area average onto independent B."""
    from glass_report import candidate
    from glass_score import fixed_film
    from glass_sheets import get, read

    path = root.parent / "1920/water"
    if not (path / "scores.csv").is_file():
        return
    table = read(path)
    ref = fixed_film(path / "cycles")
    if ref is None:
        return
    items = ["ref"]
    images = [ref]
    arr = [load(ref) @ Y]
    available = {r["tag"] for r in table}
    cy = next((v for v in ("cycles-adaptive", "cycles-tier3072", "cycles-tier1536") if v in available), None)
    for tag in (cy, "original-fdc-3072-5-42-1", candidate("water", 1920)):
        if any(r["tag"] == tag for r in table):
            items.append(tag)
            images.append(out / get(table, tag)["png"])
            arr.append(load(images[-1]) @ Y)
    frames = np.asarray(arr)
    assert frames.shape[1:] == (1080, 1920)
    rows, profiles = profile_samples(frames, items, False, 3)
    csvfile(root / "hd-edges.csv", rows)
    # The two HD images use distinct samples and are compared against
    # the same independent lower-resolution template, never each other.
    low = frames.reshape(len(arr), 360, 3, 640, 3).mean(axis=(2, 4))
    b = load(root / "B.png") @ Y

    def gradient(y):
        return y[..., 271:351, 354:425] - y[..., 269:349, 354:425]

    dot = (gradient(low) * gradient(b)).sum(axis=(1, 2))
    stats = summarize(rows)
    for z in stats:
        z["projected_contrast_6px"] = dot[items.index(z["frame"])] / dot[0]
    csvfile(root / "hd-summary.csv", stats)

    if len(items) >= 2 and items[-1] == candidate("water", 1920):
        draw_hd(images, items, stats, profiles)


def draw_hd(images, items, stats, profiles):
    panel, draw = sheet(1864, 1050)
    text(draw, (32, 18), "水杯   /   1920 × 1080 亮带剖面", 32, bold=True)
    text(
        draw,
        (33, 77),
        "原像素局部     ·     种子 117 的固定 8192 参考与种子 42 的渲染对照     ·     71 个位置、两侧共 142 条边",
        20,
        muted,
    )
    colors, labels = [], []
    for key in items:
        if key == "ref":
            color, label = "#f4f6fa", "Cycles 固定 8192"
        elif key.startswith("cycles-"):
            limit = key.removeprefix("cycles-tier") if "tier" in key else "8192"
            color, label = gold, "Cycles 自适应 ≤ " + limit
        elif key.startswith("original-"):
            color, label = "#a7bbd9", "原路径 ≤ 3072"
        else:
            color, label = teal, "八层光子图 ≤ 3072"
        colors.append(color)
        labels.append(label)
    for j, (color, label, path) in enumerate(zip(colors, labels, images)):
        x = 32 + round((1800 - 441) * j / (len(items) - 1))
        text(draw, (x, 128), label, 21, color, True)
        with Image.open(path) as im:
            panel.paste(im.convert("RGB").crop((945, 756, 1386, 1062)), (x, 173))
    text(draw, (32, 519), "同一亮带的显示亮度    /    x = 1171 px", 21, bold=True)
    values = profiles[1171]
    top = values.max() * 1.06
    for i in range(6):
        y = 834 - 46 * i
        draw.line((98, y, 796, y), fill="#344359")
        text(draw, (33, y - 11), f"{top * i / 5:.2f}", 16, muted)
    cy = round(292 + 12 * 0.47) * 3 + 1
    for i in range(7):
        x = 98 + i * 698 / 6
        text(draw, (x - 15, 845), str(cy - 111 + 37 * i), 16, muted)
    text(draw, (808, 845), "y", 16, muted)
    for j in [*reversed(range(len(items) - 1)), len(items) - 1]:
        draw.line(
            [(98 + i * 698 / 222, 834 - 230 * value / top) for i, value in enumerate(values[j])],
            fill=colors[j],
            width=3,
        )
    text(draw, (890, 519), "相对固定 8192 参考的配对变化", 21, bold=True)
    offsets = (890, 1170, 1342, 1505, 1665)
    for x, h in zip(offsets, ("渲染方式", "过渡宽度", "半高位移", "峰值比", "6 px 对比度")):
        text(draw, (x, 589), h, 18, muted)
    for j, key in enumerate(items):
        r = next(v for v in stats if v["frame"] == key and v["side"] == "both")
        vals = (
            labels[j],
            f"{r['median_delta_width']:+.3f} px",
            f"{r['median_abs_shift']:.3f} px",
            f"{r['peak_ratio']:.2%}",
            f"{r['projected_contrast_6px']:.2%}",
        )
        for x, value in zip(offsets, vals):
            text(draw, (x, 649 + 57 * j), value, 19, colors[j])
    draw.line((32, 904, 1832, 904), fill="#344359")
    text(
        draw,
        (32, 928),
        "宽度取各边 10%–90% 过渡宽度之差的中位数。半高位移取 50% 位置绝对差的中位数。均在高清图上测量，单位为高清像素。",
        19,
        muted,
    )
    text(
        draw,
        (32, 975),
        "仅 6 px 对比度使用 3 × 3 面积平均，再投影到独立的低分辨率 B 图。高清固定参考合计 8192 spp，和原分辨率的双参考分开计算。",
        19,
        muted,
    )
    panel.save(root / "sharpness-hd.png")


def run(linear):
    frames, names = get_images(linear)
    rows, profiles = profile_samples(frames, names, linear, 1)
    # The two independent gradient fields provide an estimate of the
    # noise-free gradient energy. Project each new frame onto the mean
    # reference. Noise shared with A or B precludes scoring those two here.
    proj = []
    for step in (1, 2, 3):
        g = frames[:, 270 + step : 350 + step, 354:425] - frames[:, 270 - step : 350 - step, 354:425]
        denom = (g[0] * g[1]).sum()
        for i in range(3, len(frames)):
            proj.append(
                {
                    "space": "linear" if linear else "AgX",
                    "frame": names[i],
                    "span": 2 * step,
                    "contrast_ratio": float((g[i] * g[2]).sum() / denom),
                }
            )
    return rows, profiles, proj, names


def summarize(rows):
    outrows = []
    for space in ("linear", "AgX"):
        for side in ("upper", "lower", "both"):

            def select(frame, space=space, side=side):
                return np.array(
                    [
                        [r[k] for k in ("edge10_90", "half_pos", "max_slope", "peak")]
                        for r in rows
                        if r["space"] == space
                        and r["frame"] == frame
                        and (side == "both" or r["side"] == side)
                    ]
                )

            ref = select("ref")
            for frame in dict.fromkeys(r["frame"] for r in rows):
                arr = select(frame)
                if not len(arr):
                    continue
                assert np.isfinite(arr).all()
                diff = arr - ref
                outrows.append(
                    {
                        "space": space,
                        "frame": frame,
                        "side": side,
                        "n": len(arr),
                        "median_width": np.median(arr[:, 0]),
                        "median_delta_width": np.median(diff[:, 0]),
                        "p90_abs_delta_width": np.quantile(abs(diff[:, 0]), 0.9),
                        "median_abs_shift": np.median(abs(diff[:, 1])),
                        "median_slope": np.median(arr[:, 2]),
                        "slope_ratio": np.median(arr[:, 2] / ref[:, 2]),
                        "peak_ratio": np.median(arr[:, 3] / ref[:, 3]),
                    }
                )
    return outrows


def draw_profiles(stats, contrast, profiles):
    new = "cascade.d.n1152.s3.k131072"
    suf = "-st2-3072-5-42-"
    names = (new + ".u" + suf + "2@3072", new + suf + "3@3072")
    if not set(names) <= {row["frame"] for row in stats}:
        return
    comp = (
        root / "A.png",
        root / "B.png",
        root / "ref.png",
        out / "transport" / tag(42, False) / "water/water_3072spp.png",
        root.parent / "640/water" / names[1].split("@")[0] / "water_3072spp.png",
    )
    board, draw = sheet(1576, 1042)
    text(draw, (32, 22), "水杯   /   亮带两侧的锐度", 33, bold=True)
    text(
        draw,
        (34, 76),
        "640 × 360     71 条剖面，142 条边     ·     Cycles 两次独立积分，在线性空间平均后统一显示     ·     局部最近邻放大 2 倍",
        19,
        muted,
    )
    for j, (path, title) in enumerate(
        zip(
            comp,
            ("Cycles A    8192", "Cycles B    8192", "平均    16384", "原网格    704", "加密网格    1152"),
        )
    ):
        x = 32 + 304 * j
        text(draw, (x, 129), title, 20, (muted, muted, "#ffffff", gold, teal)[j], True)
        with Image.open(path) as f:
            tile = f.convert("RGB").crop((315, 252, 462, 354))
            board.paste(tile.resize((294, 204), Image.Resampling.NEAREST), (x, 168))
    palette = ("#f4f6fa", gold, teal)
    text(draw, (32, 404), "亮度剖面    /    x = 390 px", 22, bold=True)
    for i, label in enumerate(("平均参考", "原网格", "加密网格")):
        x = 944 + 204 * i
        draw.line((x, 423, x + 32, 423), fill=palette[i], width=3)
        text(draw, (x + 44, 406), label, 19, palette[i])
    for idx, (prof, frames) in enumerate(profiles):
        space = ("linear", "AgX")[idx]
        x0 = 34 + 768 * idx
        data = ("ref", ("raw42", "oidn42")[idx], names[idx])
        vals = [prof[390][frames.index(u)] for u in data]
        text(draw, (x0, 462), ("线性亮度  /  降噪前", "AgX 显示亮度  /  OIDN 后")[idx], 20, muted)
        x1 = x0 + 60
        high = max(v.max() for v in vals) * 1.07
        for j in range(5):
            y = 697 - 46 * j
            draw.line((x1, y, x1 + 645, y), fill="#324156")
            text(draw, (x0, y - 12), f"{high * j / 4:.2f}", 15, muted)
        for j in range(5):
            x = x1 + j * 645 / 4
            text(draw, (x - 19, 702), str(round(292 + 12 * 0.47) - 36 + j * 18), 15, muted)
        text(draw, (x1 + 663, 702), "y", 16, muted)
        for j in (0, 1, 2):
            pts = [
                (x1 + (i - 1) * 645 / 72, 697 - 184 * v / high) for i, v in enumerate(vals[j]) if 1 <= i <= 73
            ]
            draw.line(pts, fill=palette[j], width=(5, 2, 2)[j])
        for xx, hd in zip(
            (0, 153, 300, 431, 549), ("成像", "过渡宽度 Δ", "半高移位", "峰值比", "两像素对比度")
        ):
            text(draw, (x0 + xx, 751), hd, 17, muted)
        for j, key in enumerate(data):
            row = next(v for v in stats if (v["space"], v["frame"], v["side"]) == (space, key, "both"))
            val = next(
                (
                    v["contrast_ratio"]
                    for v in contrast
                    if (v["space"], v["frame"], v["span"]) == (space, key, 2)
                ),
                1,
            )
            for xx, s in zip(
                (0, 153, 300, 431, 549),
                (
                    ("平均参考", "原网格", "加密网格")[j],
                    f"{row['median_delta_width']:+.3f} px",
                    f"{row['median_abs_shift']:.3f} px",
                    f"{row['peak_ratio']:.1%}",
                    f"{val:.1%}",
                ),
            ):
                text(draw, (x0 + xx, 790 + 40 * j), s, 18, palette[j])
    draw.line((32, 925, 1540, 925), fill="#324156")
    text(
        draw,
        (32, 945),
        "过渡宽度为 10% 到 90% 的每边配对差中位数。半高移位为 50% 位置的绝对差中位数。负值表示过渡变窄。",
        18,
        muted,
    )
    text(
        draw,
        (32, 981),
        "两像素对比度用 A、B 梯度互积校正噪声。网格对照使用种子 42，两版均以 3072 spp 为上限。",
        18,
        muted,
    )
    board.save(root / "sharpness.png")


if __name__ == "__main__":
    check_hd()
    a, p, lp, ln = run(True)
    b, q, ap, an = run(False)
    csvfile(root / "contrast.csv", lp + ap)
    stats = summarize(a + b)
    csvfile(root / "edges.csv", a + b)
    csvfile(root / "summary.csv", stats)
    draw_profiles(stats, lp + ap, [(p, ln), (q, an)])
    for r in stats:
        if r["side"] == "both":
            print(" ".join(str(round(v, 4)) if isinstance(v, float) else str(v) for v in r.values()))
