"""Compare like-for-like gate passes, raw two-seed noise and independent 8192-spp checks."""

import numpy as np
from PIL import Image
from score import (
    Metrics,
    boxes,
    csvfile,
    db,
    load,
    out,
    quality,
    read,
    roi,
    scenes,
    studio,
)
from sheets import gold, ink, label, muted, openpng, sheet, teal, text
from sheets import read as scores


def paired():
    rows = scores()
    result = []
    for name in scenes:
        group = [r for r in rows if r["scene"] == name]

        def fastest(items):
            items = [r for r in items if r["meets128"] == "True"]
            return min(items, key=lambda r: float(r["ms"])) if items else None

        base = fastest(r for r in group if r["engine"] == "classic")
        cyc = fastest(r for r in group if r["engine"] == "cycles")
        for tag in sorted({r["tag"] for r in group if r["engine"] == "nb"}):
            options = [r for r in group if r["tag"] == tag]
            picked = fastest(options)
            src = picked or max(options, key=lambda r: float(r["PSNR"]))
            result.append(
                {
                    "scene": name,
                    "round": tag,
                    "pass128": bool(picked),
                    "spp": src["spp"],
                    "ms": src["ms"],
                    "cycles_tag": cyc["tag"] if cyc else "",
                    "cycles_spp": cyc["spp"] if cyc else "",
                    "cycles_ms": cyc["ms"] if cyc else "",
                    "original_ms": base["ms"],
                    "vs_cycles": round(float(cyc["ms"]) / float(src["ms"]), 3) if picked and cyc else "",
                    "vs_original": round(float(base["ms"]) / float(src["ms"]), 3) if picked else "",
                    **{k: src[k] for k in (*quality, "miss128", "meetsNoise", "outlier", "path")},
                }
            )
    csvfile(out / "paired.csv", result)


def replicate():
    name = scenes[0]
    ref = Metrics(name)
    replicas = []
    for seed in [42, 171, 353]:
        for stage in ("classic", "d0-", "d1-"):
            d = out / "replica" / (stage + str(seed)) / name
            if stage == "classic" and seed == 42:
                d = out / "classic" / name
            if not (d / "results.json").exists():
                continue
            spp = 128 if stage == "classic" else 144
            row = next(r for r in read(d / "results.json") if r["spp"] == spp)
            assert row["device"] == "metal" and row["runs"] == 3 and seed == row["seed"]
            metrics = ref.score(load(row["png"]))
            if stage == "classic":
                base = metrics
            replicas.append(
                {
                    "seed": seed,
                    "stage": stage.rstrip("-"),
                    "spp": spp,
                    "ms": round(row["warm_ms"], 3),
                    **metrics,
                    "miss128": " ".join(k for k in quality if metrics[k] < base[k]),
                }
            )
    csvfile(out / "replicates.csv", replicas)


def raw(name, ref):
    result = []
    for exp in ("raw", "test"):
        dirs = [out / "probe" / (exp + str(seed)) / name for seed in [42, 171]]
        if not all((d / "results.json").exists() for d in dirs):
            continue
        a, b = [load(read(d / "results.json")[0]["png"]) for d in dirs]
        e = (a - b) ** 2 / 2
        result.append(
            {
                "scene": name,
                "variant": exp,
                "spp": 128,
                "noise": db(e),
                "subject": db(e[roi(boxes[name][0])]),
                "secondary": db(e[roi(boxes[name][1])]),
                "vs_ref_42": db((a - ref.r) ** 2),
                "vs_ref_171": db((b - ref.r) ** 2),
                "bias": round(float((((a + b) / 2) - ref.r)[roi(boxes[name][1])].mean() * 255), 4),
            }
        )
    return result


def high(name, ref):
    results = []
    noise = ref.noise()
    if name == scenes[0]:
        sources = [("eq5", studio / "nbref/perfume_glass_8192spp.png")]
    else:
        sources = []
    for tag in ("original", "converged"):
        file = out / "probe" / tag / name / "results.json"
        if file.exists():
            r = read(file)[0]
            assert r["device"] == "metal" and r["spp"] == 8192 and r["flags"]["DENOISE"] == "0"
            sources.append((tag, r["png"]))
    for tag, file in sources:
        vals = ref.score(load(file))
        results.append(
            {
                "scene": name,
                "variant": tag,
                "spp": 8192,
                **vals,
                "noise_db": noise["PSNR"],
                "missNoise": " ".join(k for k in quality if vals[k] < noise[k]),
                "path": str(file),
            }
        )
    return results


def high_sheet(data):
    # Show the full image and a pair of registered detail crops at the same scale.
    canvas, draw = sheet(1920, 120 + 410 * len(scenes))
    text(draw, (25, 15), "透射与焦散    /    8192 spp 收敛核对", 31, bold=True)
    text(
        draw,
        (25, 68),
        "两边均关闭自适应和降噪。右侧为相同区域，末列为绝对误差 × 8。橙色表示仍有指标未达参考噪声估计。",
        20,
        muted,
    )
    for k, name in enumerate(scenes):
        row = next(r for r in data if r["scene"] == name and r["variant"] == "converged")
        a = openpng(out / "reference" / name / "ref.png")
        b = openpng(row["path"])
        y = 117 + 410 * k
        text(draw, (25, y), label[name] + "    /    " + str(a.width) + " × " + str(a.height), 23, teal, True)
        for j, pic in enumerate((a, b)):
            x = 25 + j * 496
            text(draw, (x, y + 43), ("Cycles   8192 spp", "NeoBlender   8192 spp")[j], 20, ink)
            canvas.paste(pic.resize((480, 270), Image.Resampling.LANCZOS), (x, y + 79))
        text(draw, (25, y + 358), f"参考噪声估计    {row['noise_db']:.2f} dB", 19, muted)
        text(
            draw,
            (521, y + 358),
            f"{row['PSNR']:.2f} dB     SSIM {row['SSIM']:.5f}     >24 级差异 {row['outlier']} px",
            18,
            gold if row["missNoise"] else teal,
        )
        rect = boxes[name][int(name == "water")]
        if name == scenes[0]:
            rect = (527, 287, 757, 491)
        pair = [pic.crop(rect) for pic in [a, b]]
        err = Image.fromarray(
            np.uint8(np.clip(8 * np.abs(np.array(pair[0], float) - np.array(pair[1], float)), 0, 255))
        )
        for j, pic in enumerate([*pair, err]):
            x = 1030 + j * 294
            text(draw, (x, y + 43), ("Cycles 局部", "NeoBlender 局部", "绝对误差 × 8")[j], 20, ink)
            scale = min(277 / pic.width, 270 / pic.height)
            dims = round(pic.width * scale), round(pic.height * scale)
            canvas.paste(
                pic.resize(dims, Image.Resampling.NEAREST),
                (x + (277 - dims[0]) // 2, y + 79 + (270 - dims[1]) // 2),
            )
    canvas.save(out / "convergence.png")


if __name__ == "__main__":
    paired()
    replicate()
    high_rows, raw_rows = [], []
    for name in scenes:
        if not (out / "reference" / name / "ref.png").exists():
            continue
        ref = Metrics(name)
        high_rows += high(name, ref)
        raw_rows += raw(name, ref)
    csvfile(out / "convergence.csv", high_rows)
    csvfile(out / "variance.csv", raw_rows)
    if sum(r["variant"] == "converged" for r in high_rows) == len(scenes):
        high_sheet(high_rows)
