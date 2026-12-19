"""Compare like-for-like gate passes, raw two-seed noise and independent 8192-spp checks."""

from statistics import median

import numpy as np
from PIL import Image, ImageDraw
from run import patches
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


def replicate(name, ref):
    replicas = []
    for seed in (42, 171, 353):
        base = None
        for stage in ("classic", "d0-", "d1-", "guard-", "extra-"):
            d = out / "replica" / (stage + str(seed)) / name
            if stage == "classic" and seed == 42:
                d = out / "classic" / name
            if not (d / "results.json").exists():
                continue
            for row in read(d / "results.json"):
                spp = row["spp"]
                if stage == "classic" and spp != 128:
                    continue
                assert row["device"] == "metal" and row["runs"] == 3 and seed == row["seed"]
                metrics = ref.score(load(row["png"]))
                if stage == "classic":
                    base = metrics
                if base is None:
                    continue
                replicas.append(
                    {
                        "scene": name,
                        "seed": seed,
                        "stage": stage.rstrip("-"),
                        "spp": spp,
                        "ms": round(row["warm_ms"], 3),
                        **metrics,
                        "miss128": " ".join(k for k in quality if metrics[k] < base[k]),
                        "path": str(row["png"]),
                    }
                )
        if not base:
            continue
        if seed == 42:
            for row in scores():
                if row["scene"] != name or row["tag"] not in ("cyclesFine", "cycles0.01"):
                    continue
                replicas.append(
                    {
                        "scene": name,
                        "seed": seed,
                        "stage": "cycles",
                        "spp": int(row["spp"]),
                        "ms": float(row["ms"]),
                        **{k: float(row[k]) for k in base},
                        "miss128": row["miss128"],
                        "path": str(out.parent / row["path"]),
                    }
                )
        else:
            receipt = out / f"replica/cycles{seed}" / name / "0.01.json"
            if not receipt.exists():
                continue
            for row in read(receipt):
                assert row["seed"] == seed and row["device"] == "metal" and row["adaptive"] == 0.01
                metrics = ref.score(load(row["png"]))
                replicas.append(
                    {
                        "scene": name,
                        "seed": seed,
                        "stage": "cycles",
                        "spp": row["spp"],
                        "ms": round(row["warm_ms"], 3),
                        **metrics,
                        "miss128": " ".join(k for k in quality if metrics[k] < base[k]),
                        "path": row["png"],
                    }
                )
    return replicas


def validation(records):
    results = []
    for name in scenes:
        data = [r for r in records if r["scene"] == name]
        classic = [r for r in data if r["stage"] == "classic"]
        if len(classic) != 3:
            continue
        baseline = median(r["ms"] for r in classic)
        cy = []
        for seed in (42, 171, 353):
            passed = [r for r in data if r["seed"] == seed and r["stage"] == "cycles" and not r["miss128"]]
            if passed:
                cy.append(min(passed, key=lambda r: r["ms"]))
        if len(cy) != 3:
            continue
        c_ms = median(r["ms"] for r in cy)
        for stage, spp in sorted(
            {(r["stage"], r["spp"]) for r in data if r["stage"] not in ("classic", "cycles")}
        ):
            group = [r for r in data if r["stage"] == stage and r["spp"] == spp]
            if {r["seed"] for r in group} != {42, 171, 353}:
                continue
            ms = median(r["ms"] for r in group)
            passed = sum(not r["miss128"] for r in group)
            results.append(
                {
                    "scene": name,
                    "variant": stage,
                    "spp": spp,
                    "passed": passed,
                    "original_ms": baseline,
                    "experimental_ms": ms,
                    "cycles_adaptive": 0.01,
                    "cycles_spp": "/".join(str(r["spp"]) for r in cy),
                    "cycles_ms": c_ms,
                    "vs_original": round(baseline / ms, 3) if passed == 3 else "",
                    "vs_cycles": round(c_ms / ms, 3) if passed == 3 else "",
                    "min_PSNR": min(r["PSNR"] for r in group),
                    "min_SSIM": min(r["SSIM"] for r in group),
                    "misses": " ".join(f"{r['seed']} {r['miss128']}" for r in group if r["miss128"]),
                }
            )
    csvfile(out / "validation.csv", results)


def off(name):
    files = [out / "probe" / variant / name / "results.json" for variant in ("raw42", "off")]
    if not all(f.exists() for f in files):
        return []
    a, b = [read(f)[0] for f in files]
    assert a["flags"].keys() == b["flags"].keys()
    for k in a["flags"]:
        if k != "NB_DUMP_AOV":
            assert a["flags"][k] == b["flags"][k]
    v = np.abs(load(a["png"]) - load(b["png"]))
    return [
        {
            "scene": name,
            "seed": 42,
            "spp": 128,
            "different_pixels": int((v > 0).any(axis=2).sum()),
            "max_code_diff": round(float(255 * v.max())),
        }
    ]


def raw(name, ref):
    result = []
    for exp in ("raw", "test", "short"):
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


def patch_scores(name, ref):
    x, y, w, h = patches[name]
    area = np.s_[y : y + h, x : x + w]
    r = ref.r[area]
    scale = ref.delta[area] / np.sqrt(2)
    records = []
    for src in sorted((out / "cpu8192" / name).glob("d*.json")):
        meta = read(src)
        assert meta["rect"] == list(patches[name]) and meta["device"] == "cpu" and meta["spp"] == 8192
        dif = load(meta["png"]) - r
        assert dif.shape == r.shape
        records.append(
            {
                "scene": name,
                "device": "cpu",
                "spp": 8192,
                "ideal": meta["flags"]["NB_CAUSTICS_DELTA"],
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "PSNR": db(dif * dif),
                "noise_db": db(scale * scale),
                "outlier": int((np.abs(dif).max(-1) > 24.0001 / 255).sum()),
                "mean_error": round(255 * float(dif.mean()), 4),
                "red_bias": round(255 * float(dif[:, :, 0].mean()), 4),
                "file": meta["png"],
            }
        )
    return records


def high_sheet(rows):
    canvas, draw = sheet(1840, 118 + 332 * len(scenes))
    text(draw, (24, 14), "透射与焦散    /    8192 spp 局部核验", 30, bold=True)
    text(
        draw,
        (24, 66),
        "固定胶片坐标，关闭自适应与降噪。NeoBlender 仅在标记区域用 CPU 算到 8192 spp，局部不参与计时。",
        20,
        muted,
    )
    for k, name in enumerate(scenes):
        row = next(r for r in rows if r["scene"] == name and r["ideal"] == int(name == scenes[0]))
        full = openpng(out / "reference" / name / "ref.png")
        x, y, w, h = patches[name]
        a = full.crop((x, y, x + w, y + h))
        b = openpng(row["file"])
        e = Image.fromarray(
            np.uint8(np.clip(np.abs(np.asarray(b, float) - np.asarray(a, float)) * 6, 0, 255))
        )
        top = 118 + k * 332
        text(draw, (25, top), label[name] + f"    /    {w} × {h}", 22, teal, True)
        preview = full.resize((423, 238), Image.Resampling.LANCZOS)
        pd = ImageDraw.Draw(preview)
        pd.rectangle(tuple(round(v * 423 / full.width) for v in (x, y, x + w, y + h)), outline=gold, width=2)
        canvas.paste(preview, (25, top + 45))
        for j, pic in enumerate([a, b, e]):
            left = 480 + j * 453
            text(draw, (left, top), ["Cycles  /  Metal", "NeoBlender  /  CPU", "绝对误差 × 6"][j], 21, ink)
            scale = min(422 / w, 238 / h)
            dims = round(w * scale), round(h * scale)
            canvas.paste(
                pic.resize(dims, Image.Resampling.NEAREST),
                (left + (422 - dims[0]) // 2, top + 45 + (238 - dims[1]) // 2),
            )
        text(draw, (480, top + 288), f"参考噪声估计   {row['noise_db']:.2f} dB", 18, muted)
        text(
            draw,
            (933, top + 288),
            f"{row['PSNR']:.2f} dB    /    平均偏差 {row['mean_error']:+.2f} 级",
            18,
            gold if row["PSNR"] < row["noise_db"] else teal,
        )
        text(draw, (1386, top + 288), f"相差超过 24 级    {row['outlier']} 像素", 18, muted)
    canvas.save(out / "convergence.png")


if __name__ == "__main__":
    paired()
    checks = []
    replicas = []
    patches_data, raw_rows = [], []
    for name in scenes:
        if not (out / "reference" / name / "ref.png").exists():
            continue
        ref = Metrics(name)
        if name == scenes[0]:
            file = studio / "nbref/perfume_glass_8192spp.png"
            vals = ref.score(load(file))
            noise = ref.noise()
            csvfile(
                out / "convergence.csv",
                [
                    {
                        "scene": name,
                        "variant": "eq5",
                        "spp": 8192,
                        **vals,
                        "noise_db": noise["PSNR"],
                        "missNoise": " ".join(k for k in quality if vals[k] < noise[k]),
                        "path": str(file),
                    }
                ],
            )
        checks += off(name)
        replicas += replicate(name, ref)
        patches_data += patch_scores(name, ref)
        raw_rows += raw(name, ref)
    csvfile(out / "off.csv", checks)
    csvfile(out / "replicates.csv", replicas)
    validation(replicas)
    csvfile(out / "patches.csv", patches_data)
    csvfile(out / "variance.csv", raw_rows)
    if len(patches_data) == 5:
        high_sheet(patches_data)
