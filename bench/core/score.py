"""Score untouched renderer outputs. Generate CSVs and contact sheets, without regrading images."""

import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter

root = Path(sys.argv[1]).resolve()
one, two = root / "round1", root / "round2"


def csvout(dest, rows):
    if rows:
        with dest.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


def pixels(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0


def quality(a, b):
    x, y = pixels(a), pixels(b)
    err = np.mean((x - y) ** 2)

    # Same 7x7, sample-covariance, per-channel convention as skimage defaults.
    def mean(t):
        return uniform_filter(t, (7, 7, 1))

    mx, my = mean(x), mean(y)
    xx, yy, xy = (x * (49 / 48) for x in (mean(x * x) - mx * mx, mean(y * y) - my * my, mean(x * y) - mx * my))
    sim = (2 * mx * my + 0.01**2) * (2 * xy + 0.03**2) / ((mx * mx + my * my + 0.01**2) * (xx + yy + 0.03**2))
    return (round(-10 * math.log10(max(err, 1e-16)), 4), round(float(sim[3:-3, 3:-3].mean()), 6))


def sheet(dest, header, rows):
    first = Image.open(rows[0][0][0])
    w, h = first.size
    cols = len(rows[0])
    full = Image.new("RGB", (24 + (w + 16) * cols, 98 + (h + 54) * len(rows)), "#11151c")
    draw = ImageDraw.Draw(full)

    def font(size, bold=False):
        return ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", size, index=int(bold))

    draw.text((20, 16), header, font=font(31, True), fill="#e7f0fa")
    draw.text(
        (21, 61),
        "NEOBLENDER    /    METAL    +    M4 PRO                                      "
        + str(w)
        + " × "
        + str(h)
        + "     ·     AgX",
        font=font(16),
        fill="#97adc3",
    )
    for i, row in enumerate(rows):
        for j, (path, title) in enumerate(row):
            x = 20 + (w + 16) * j
            y = 97 + i * (h + 54)
            tile = Image.open(path).convert("RGB")
            assert tile.size == (w, h)
            full.paste(tile, (x, y))
            draw.text((x + 1, y + h + 9), title, fill=("#a1f5db" if j == 1 else "#cad4e2"), font=font(19))
    full.save(dest)


def records(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def mix():
    rows, tiles = [], []
    for name, label in [
        ("dial16", "金属旋钮"),
        ("dial64", "金属旋钮"),
        ("glass16", "磨砂玻璃"),
        ("caustic16", "焦散"),
    ]:
        if not (one / (name + ".jsonl")).exists():
            continue
        r = records(one / (name + ".jsonl"))[0]
        d = one / name
        ref = one / (name.rstrip("0123456789") + "_ref") / "reference.png"
        if not ref.exists():
            continue

        def med(k, r=r):
            return round(statistics.median(r[k][1:]), 3)

        first, cap, edit, fresh = round(r["capture_ms"][0], 3), med("capture_ms"), med("edit_ms"), med("fresh_ms")
        q1, q2 = quality(d / "mixed.png", ref), quality(d / "fresh.png", ref)
        rows.append(
            {
                "scene": name,
                "first_ms": first,
                "capture_ms": cap,
                "edit_ms": edit,
                "fresh_ms": fresh,
                "display_ms": med("display_ms"),
                "speedup": round(fresh / edit, 3),
                "five_edits_speedup": round((med("original_ms") + 5 * fresh) / (cap + 5 * edit), 3),
                "psnr_edit": q1[0],
                "psnr_fresh": q2[0],
                "ssim_edit": q1[1],
                "ssim_fresh": q2[1],
                "conservation": r["max_error"],
                "edit_vs_fresh": quality(d / "mixed.png", d / "fresh.png")[0],
                "base_vs_original": quality(d / "base.png", d / "original.png")[0],
            }
        )
        tiles.append(
            [
                (d / "base.png", f"{label}   /   {r['spp']} spp    原灯光"),
                (d / "mixed.png", f"重打光    {edit:.1f} ms    {q1[0]:.2f} dB"),
                (d / "fresh.png", f"重新追踪    {fresh:.1f} ms    {q2[0]:.2f} dB"),
            ]
        )
    if rows:
        csvout(one / "speed.csv", rows)
        sheet(one / "compare.png", "换灯色和亮度   /   复用光路与重新追踪", tiles)
    if (one / "as_core.jsonl").exists() and (one / "as_default.jsonl").exists():
        pairs = []
        for mode in ["move", "edit"]:
            for i in [0, 1, 8, 9, 13]:
                img = f"{mode}_{i}.png"
                a, b = one / "as_default" / img, one / "as_core" / img
                pairs.append(
                    {
                        "frame": img,
                        "mae": round(float(np.abs(pixels(a) - pixels(b)).mean() * 255), 5),
                        "psnr": quality(a, b)[0],
                    }
                )
        csvout(one / "geometry.csv", pairs)


def multi():
    ref = two / "ref/lanterns_8192spp.png"
    rows = []
    if not ref.exists():
        return
    for method in [
        "base",
        "off",
        "grid",
        "ris2",
        "ris4",
        "ris8",
        "base_raw",
        "grid_raw",
        "ris4_raw",
        "den_metal-nn",
        "den_quality",
        "den_atrous",
        "den_none",
        "adaptive",
        "adaptive32",
        "grid128",
        "spatial",
        "spatial_raw",
        "guided",
        "guided8",
        "guided_raw",
        "guided8_raw",
    ]:
        data = two / (method + ".jsonl")
        if not data.exists():
            continue
        for r in records(data):
            assert r["device"] == "metal"
            im = two / method / f"lanterns_{r['spp']}spp.png"
            psnr, ssim = quality(im, ref)
            rows.append(
                {
                    "method": method,
                    "spp": r["spp"],
                    "warm_ms": round(r["warm_ms"], 3),
                    "psnr": psnr,
                    "ssim": ssim,
                    "denoiser": r["denoiser"],
                    "trace_ms": round(r["trace_ms"], 3),
                    "denoise_ms": round(r["denoise_ms"], 3),
                }
            )
    if (two / "cycles/ref.jsonl").exists():
        for r in records(two / "cycles/warm.jsonl"):
            psnr, ssim = quality(r["png"], two / "cycles/cycles_2048.png")
            rows.append(
                {
                    "method": "cycles",
                    "spp": r["spp"],
                    "warm_ms": round(r["warm_ms"], 3),
                    "psnr": psnr,
                    "ssim": ssim,
                    "denoiser": "OIDN",
                    "trace_ms": "",
                    "denoise_ms": "",
                }
            )
    csvout(two / "speed.csv", rows)
    if (two / "ref.aov").exists():
        hdr = []
        for mode in ["ref", "base", "grid", "ris4", "spatial", "guided", "guided8"]:
            path = two / (mode + ".aov")
            if not path.exists():
                continue
            rgb = np.fromfile(path, dtype="<f4", offset=8, count=640 * 360 * 3).reshape(-1, 3).astype(float)
            assert np.isfinite(rgb).all()
            if mode == "ref":
                gt = rgb
            lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
            hdr.append(
                {
                    "method": mode,
                    "mean": lum.mean(),
                    "r": rgb[:, 0].mean(),
                    "g": rgb[:, 1].mean(),
                    "b": rgb[:, 2].mean(),
                    "rmse": np.sqrt(np.mean((rgb - gt) ** 2)),
                }
            )
        csvout(two / "hdr.csv", hdr)


def timings():
    stats = []
    if (one / "bvh.jsonl").exists():
        r = records(one / "bvh.jsonl")
        for n in sorted({x["n"] for x in r}):
            for k in ["build_ms", "shadow_ms"]:
                a, b = [
                    statistics.median(x[k] for x in r if x["core"] == core and x["n"] == n)
                    for core in [False, True]
                ]
                stats.append(
                    {
                        "op": k,
                        "n": n,
                        "default_ms": round(a, 4),
                        "core_ms": round(b, 4),
                        "speedup": round(a / b, 3),
                    }
                )
    if (one / "as_core.jsonl").exists() and (one / "as_default.jsonl").exists():
        for k in ["moved_ms", "edit_ms"]:
            a, b = [
                statistics.median(records(one / ("as_" + mode + ".jsonl"))[0][k][1:])
                for mode in ["default", "core"]
            ]
            stats.append(
                {
                    "op": k,
                    "n": records(one / "as_core.jsonl")[0]["tris"],
                    "default_ms": round(a, 4),
                    "core_ms": round(b, 4),
                    "speedup": round(a / b, 3),
                }
            )
    csvout(one / "acceleration.csv", stats)


def prepare():
    rows = []
    for i in range(3):
        names = [f"prepare_{v}_{i}" for v in range(2)]
        if not all((one / (k + ".jsonl")).exists() for k in names):
            continue
        src, dst = [records(one / (k + ".jsonl"))[0] for k in names]
        assert not src["core"] and dst["core"]
        for op, prefix in [("moved_ms", "move"), ("edit_ms", "edit")]:
            errors = []
            for j in [0, 1, 8, 9, 13]:
                a, b = [pixels(one / k / f"{prefix}_{j}.png") for k in names]
                errors.append(int(np.count_nonzero(np.any(a != b, axis=2))))
            t0, t1 = [statistics.median(x[op][1:]) for x in (src, dst)]
            rows.append(
                {
                    "trial": i,
                    "operation": prefix,
                    "base_ms": round(t0, 3),
                    "core_ms": round(t1, 3),
                    "speedup": round(t0 / t1, 3),
                    "different_px": sum(errors),
                }
            )
    csvout(one / "prepare.csv", rows)


def summary():
    if not (two / "speed.csv").exists():
        return
    rows = list(csv.DictReader((two / "speed.csv").open()))
    bykey = {(r["method"], int(r["spp"])): r for r in rows}

    def tile(method, spp, label):
        r = bykey[(method, spp)]
        image = two / method / (f"cycles_{spp}.png" if method == "cycles" else f"lanterns_{spp}spp.png")
        return (
            image,
            f"{label}   ·   {spp} spp     {float(r['warm_ms']):.1f} ms     {float(r['psnr']):.2f} dB     SSIM {float(r['ssim']):.3f}",
        )

    main = []
    for k in [4, 16, 64]:
        if all((m, k) in bykey for m in ["base", "grid", "spatial"]):
            main.append([tile("base", k, "原版"), tile("grid", k, "空间选灯"), tile("spatial", k, "相邻像素复用")])
    if main:
        sheet(two / "compare.png", "65 盏点光源   /   同采样数对比，参考图 8192 spp", main)
    if all((m, 16) in bykey for m in ["den_metal-nn", "den_quality", "den_atrous"]):
        sheet(
            two / "denoise.png",
            "65 盏点光源   /   降噪和细节",
            [
                [
                    tile("den_metal-nn", k, "Metal NN"),
                    tile("den_quality", k, "OIDN 高"),
                    tile("den_atrous", k, "À trous"),
                ]
                for k in [4, 16, 64]
            ],
        )
    if all((m, 16) in bykey for m in ["base", "grid", "cycles"]):
        sheet(
            two / "engines.png",
            "同一场景   /   各自对照本引擎的收敛图",
            [
                [tile("base", k, "原版"), tile("grid", k, "空间选灯"), tile("cycles", k, "Cycles")]
                for k in [4, 16, 64]
            ],
        )
    # Discrete, measured settings only. Both metrics must clear the baseline.
    paired = []
    for r in rows:
        if r["method"] != "base":
            continue
        for engine, methods in [
            (
                "core",
                [
                    "off",
                    "grid",
                    "ris2",
                    "ris4",
                    "ris8",
                    "spatial",
                    "guided",
                    "guided8",
                    "den_metal-nn",
                    "den_quality",
                    "den_atrous",
                    "adaptive",
                    "adaptive32",
                    "grid128",
                ],
            ),
            ("cycles", ["cycles"]),
        ]:
            opts = [x for x in rows if x["method"] in methods]
            eligible = [
                x for x in opts if float(x["psnr"]) >= float(r["psnr"]) and float(x["ssim"]) >= float(r["ssim"])
            ]
            best = min(eligible, key=lambda x: float(x["warm_ms"])) if eligible else {}
            within = [x for x in opts if float(x["warm_ms"]) <= float(r["warm_ms"])]
            peak = max(within, key=lambda x: float(x["psnr"])) if within else {}
            paired.append(
                {
                    "base_spp": r["spp"],
                    "base_ms": r["warm_ms"],
                    "base_db": r["psnr"],
                    "base_ssim": r["ssim"],
                    "engine": engine,
                    "match": best.get("method", ""),
                    "spp": best.get("spp", ""),
                    "ms": best.get("warm_ms", ""),
                    "db": best.get("psnr", ""),
                    "ssim": best.get("ssim", ""),
                    "speedup": round(float(r["warm_ms"]) / float(best["warm_ms"]), 3) if best else "",
                    "within_budget": peak.get("method", ""),
                    "within_spp": peak.get("spp", ""),
                    "within_ms": peak.get("warm_ms", ""),
                    "within_db": peak.get("psnr", ""),
                    "within_ssim": peak.get("ssim", ""),
                }
            )
    csvout(two / "matched.csv", paired)


def detail():
    stage = root / "round3"
    rows, tiles, guides = [], [], []
    # [x0, y0, x1, y1) in the fixed 640 x 360 camera. Respectively:
    # clear orb's refracted checker, focused light in the shadow, metal ticks.
    regions = {"glass": (30, 150, 265, 267), "caustics": (60, 238, 207, 325), "dial": (142, 197, 357, 282)}
    for name, title in [("glass", "透明与磨砂玻璃"), ("caustics", "玻璃聚光"), ("dial", "金属旋钮")]:
        ref = stage / (name + "_ref.jsonl")
        if not ref.exists():
            continue
        reference = Path(records(ref)[0]["png"])
        rgb = pixels(reference)
        # Select high-frequency detail from the reference only, shared for every method.
        hp = rgb - uniform_filter(rgb, (3, 3, 1))
        grad = np.sqrt(np.mean(hp**2, axis=2))
        edges = grad >= np.quantile(grad, 0.90)
        group = {}
        for method in [
            "base",
            "core",
            "nn",
            "high",
            "adaptive",
            "gpu_high",
            "gpu_fast",
            "guide",
            "raw",
            "guided_raw",
        ]:
            f = stage / (name + "_" + method + ".jsonl")
            if not f.exists():
                continue
            for r in records(f):
                assert r["device"] == "metal"
                psnr, ssim = quality(r["png"], reference)
                sample = pixels(r["png"])
                x0, y0, x1, y1 = regions[name]
                delta = sample - rgb
                roi = delta[y0:y1, x0:x1]
                edge_mse = np.mean(delta[edges] ** 2)
                edge_psnr = -10 * math.log10(max(edge_mse, 1e-16))
                hp_test = sample - uniform_filter(sample, (3, 3, 1))
                contrast = np.sum(hp_test[edges] * hp[edges]) / np.sum(hp[edges] ** 2)
                row = {
                    "scene": name,
                    "method": method,
                    "spp": r["spp"],
                    "ms": round(r["warm_ms"], 3),
                    "psnr": psnr,
                    "ssim": ssim,
                    "edge_db": round(edge_psnr, 3),
                    "detail": round(contrast, 4),
                    "roi_db": round(-10 * math.log10(max(np.mean(roi**2), 1e-16)), 3),
                    "roi_bias_255": round(np.mean(roi) * 255, 4),
                    "denoiser": r["denoiser"],
                    "denoise_ms": round(r["denoise_ms"], 3),
                }
                rows.append(row)
                group[(method, r["spp"])] = (Path(r["png"]), row)
        if all((m, 16) in group for m in ["nn", "guide"]):
            examples = []
            for m, label in [("nn", "原采样"), ("guide", "折射方向引导")]:
                file, stat = group[(m, 16)]
                examples.append((file, f"{label}   /   {stat['ms']:.1f} ms   ·   局部 {stat['roi_db']:.2f} dB"))
            guides.append([*examples, (reference, title + "    /    4096 spp 参考图")])
        if all((m, 16) in group for m in ["nn", "high"]):

            def tile(method, label, group=group):
                p, r = group[(method, 16)]
                return (
                    p,
                    f"{label}   /   {r['ms']:.1f} ms   ·   {r['psnr']:.2f} dB   ·   细节区 {r['edge_db']:.2f} dB",
                )

            tiles.append(
                [tile("nn", "Metal NN"), tile("high", "OIDN 高"), (reference, title + "    /    4096 spp 参考图")]
            )
    csvout(stage / "speed.csv", rows)
    if guides:
        sheet(stage / "guide.png", "玻璃与焦散   /   引导漫反射方向，16 spp", guides)
    if tiles:
        sheet(stage / "compare.png", "高光、折射与焦散   /   16 spp 预览", tiles)


def batch():
    rows, tiles = [], []
    for i in range(3):
        tag = "batch" + str(i)
        if not (one / (tag + ".jsonl")).exists():
            continue
        head, *edits = records(one / (tag + ".jsonl"))
        assert len(edits) == 5 and all(x["trace_ms"] == 0.0 for x in edits)
        edit_ms = sum(x["edit_ms"] for x in edits)
        full_ms = sum(x["fresh_ms"] for x in edits)
        a, b = head["capture_ms"] + edit_ms, head["full_ms"] + full_ms
        rows.append(
            {
                "trial": i,
                "capture_ms": round(head["capture_ms"], 3),
                "edit_ms": round(edit_ms, 3),
                "full_ms": round(full_ms, 3),
                "new_total_ms": round(a, 3),
                "full_total_ms": round(b, 3),
                "speedup": round(b / a, 3),
                "png_write_ms": round(sum(x["write_ms"] for x in edits), 3),
            }
        )
        if i == 0:
            items = [(head["path"], "初始画面   /   64 spp")]
            for j, x in enumerate(edits):
                q = quality(x["path"], one / tag / f"full_{j}.png")
                items.append(
                    (x["path"], f"方案 {j + 1}   ·   {x['edit_ms']:.1f} ms    与重渲染比较 {q[0]:.2f} dB")
                )
            tiles = [items[:3], items[3:]]
    if rows:
        csvout(one / "batch.csv", rows)
        sheet(one / "batch.png", "一次采集，连续试五次灯光和曝光", tiles)


def sweep():
    stage = root / "round4"
    rows = []
    for trial in range(4):
        if not all((stage / f"{side}{trial}.jsonl").exists() for side in ["core", "base"]):
            continue
        new, base = (records(stage / f"{side}{trial}.jsonl") for side in ["core", "base"])
        assert len(new) == len(base) == 27
        assert all(r["trace_ms"] == 0 for r in new[1:])
        total = new[0]["first_ms"] + sum(r["edit_ms"] for r in new[1:])
        old = sum(r["render_ms"] for r in base)
        rows.append(
            {
                "trial": trial,
                "warm": int(trial > 0),
                "base_ms": round(old, 3),
                "capture_ms": round(new[0]["first_ms"], 3),
                "changes_ms": round(total - new[0]["first_ms"], 3),
                "core_ms": round(total, 3),
                "gain": round(old / total, 3),
                "base_png_ms": round(sum(r["write_ms"] for r in base), 3),
                "core_png_ms": round(sum(r["write_ms"] for r in new), 3),
                "base_wall_ms": round(base[-1]["elapsed_ms"], 3),
                "core_wall_ms": round(new[-1]["elapsed_ms"], 3),
                "wall_gain": round(base[-1]["elapsed_ms"] / new[-1]["elapsed_ms"], 3),
            }
        )
    csvout(stage / "speed.csv", rows)
    if len(rows) != 4 or not (stage / "ref.jsonl").exists():
        return
    ref = records(stage / "ref.jsonl")
    data = []
    for i, (b, n, r) in enumerate(zip(base, new, ref, strict=True)):
        bp, bs = quality(b["path"], r["path"])
        cp, cs = quality(n["path"], r["path"])
        pp, ps = quality(n["path"], b["path"])
        data.append(
            {
                "index": i,
                "base_db": bp,
                "core_db": cp,
                "delta_db": round(cp - bp, 5),
                "base_ssim": bs,
                "core_ssim": cs,
                "delta_ssim": round(cs - bs, 7),
                "pair_db": pp,
                "pair_ssim": ps,
            }
        )
    csvout(stage / "quality.csv", data)
    # Include both the biggest gain and the biggest drop.
    order = sorted(range(len(data)), key=lambda i: data[i]["delta_db"])
    tiles = []
    for i in dict.fromkeys([0, order[0], order[len(order) // 2], order[-1]]):
        q = data[i]
        tiles.append(
            [
                (base[i]["path"], f"灯光 {i:02d}    原版   /   {q['base_db']:.2f} dB"),
                (new[i]["path"], f"分组重打光    /   {q['core_db']:.2f} dB"),
                (ref[i]["path"], "独立追踪    /    1024 spp"),
            ]
        )
    sheet(stage / "compare.png", "27 组灯光   /   初始、分差最小、中位和最大", tiles)


if __name__ == "__main__":
    if len(sys.argv) == 2 or "one" in sys.argv:
        mix()
        timings()
        prepare()
        batch()
    if len(sys.argv) == 2 or "two" in sys.argv:
        multi()
        summary()
    if len(sys.argv) == 2 or "three" in sys.argv:
        detail()
    if len(sys.argv) == 2 or "four" in sys.argv:
        sweep()
