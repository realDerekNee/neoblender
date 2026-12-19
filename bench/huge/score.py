"""Gate and present full resolution AgX images. Time never substitutes for a failed metric."""

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter

ROOT = Path("target/huge")
SCENES = ["city", "scan", "hair", "texture"]


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), np.float64) / 255


def quality(x, y):
    if x.shape != y.shape or min(x.shape[:2]) < 7:
        raise ValueError("film mismatch")

    # Same sample covariance and interior SSIM as the renderer-core benchmarks.
    def box(a):
        return uniform_filter(a, (7, 7, 1))

    mx, my = box(x), box(y)
    vx, vy, cov = [(49 / 48) * v for v in (box(x * x) - mx * mx, box(y * y) - my * my, box(x * y) - mx * my)]
    s = (2 * mx * my + 0.01**2) * (2 * cov + 0.03**2) / ((mx * mx + my * my + 0.01**2) * (vx + vy + 0.03**2))
    err = (x - y) ** 2
    detail = np.mean((y - my) ** 2, axis=2)
    mask = detail >= np.quantile(detail, 0.9)

    def psnr(e):
        return -10 * math.log10(max(float(e.mean()), 1e-16))

    return np.array([psnr(err), s[3:-3, 3:-3].mean(), psnr(err[mask])])


def passed(q, gate):
    return bool(np.isfinite(q).all() and np.all(q >= gate))


def read(path):
    return json.loads((path / "result.json").read_text())


def rows(path, label):
    rec = read(path)
    first = 0
    for row in rec["rows"]:
        next_idx = first + len(row["ms"])
        if next_idx > first + 1:
            name = f"{label}{row['samples']}-{row['seed']}.png"
            yield {
                "spp": row["samples"],
                "seed": row["seed"],
                "path": str(path / name),
                "ms": median(row["ms"][1:]),
                "trace_ms": median(rec["trace_ms"][first + 1 : next_idx]) if "trace_ms" in rec else None,
            }
        first = next_idx


LABELS = {
    "city": ("城市街区", "64,051 个实例  ·  展开 200,220,924 个三角形"),
    "scan": ("Lucy 扫描", "1 个完整网格  ·  28,055,742 个三角形"),
    "hair": ("毛绒角色", "10,000,000 根独立毛发  ·  20,000,000 个控制点"),
    "texture": ("彩釉陈列", "12 张 8K 贴图  ·  3 GiB 原始像素"),
}


def put(draw, xy, text, size, fg="#e8edf0", bold=False):
    f = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", size, index=int(bold))
    draw.text(xy, text, font=f, fill=fg)


def grid(out, data, detail=False):
    bg, teal, dim = "#101820", "#7fe4cc", "#b2c5d2"
    w, h = (880, 495) if not detail else (880, 384)
    tier = data[0][1]["c_spp"]
    sheet = Image.new("RGB", (2 * w + 124, (h + 123) * len(data) + 220), bg)
    draw = ImageDraw.Draw(sheet)
    put(draw, (48, 31), "NEOBLENDER    /    超大场景    +    METAL RT", 26, teal, True)
    put(
        draw,
        (48, 80),
        "局部细节   ·   原像素放大 2 倍" if detail else "同一机位  /  1280 × 720  /  AgX",
        39,
        bold=True,
    )
    put(draw, (48, 145), "NeoBlender", 27, teal, True)
    put(draw, (76 + w, 145), "Blender 5.3   ·   Cycles", 27, bold=True)
    for i, (name, result, pair) in enumerate(data):
        y = 191 + i * (h + 123)
        label, scale = LABELS[name]
        put(draw, (48, y), f"{i + 1:02}    {label}     /     {scale}", 24, dim, True)
        for col, img in enumerate(pair):
            x = 48 + (w + 28) * col
            if detail:
                a, b = {"city": (434, 271), "scan": (451, 231), "hair": (426, 244), "texture": (508, 225)}[
                    name
                ]
                tile = img.crop((a, b, a + w // 2, b + h // 2)).resize((w, h), Image.Resampling.NEAREST)
            else:
                tile = img.resize((w, h), Image.Resampling.LANCZOS)
            sheet.paste(tile, (x, y + 48))
            caption = (
                f"{tier} spp     ·     {result['c_ms']:.2f} ms"
                if col
                else (
                    (
                        f"主采样上限 {result['spp']}，间接光 2 次，空间滤波"
                        if result["filtered"]
                        else f"{result['spp']} spp"
                    )
                    + f"     ·     {result['ms']:.2f} ms"
                    + (
                        f"     ·     {result['speedup']:.2f}×"
                        if result["quality"]
                        else "     ·     未通过画质检查"
                    )
                )
            )
            put(draw, (x, y + 57 + h), caption, 22, dim if col else teal)
    if "scan" in [d[0] for d in data]:
        put(
            draw,
            (48, sheet.height - 43),
            "Lucy    /    Stanford Computer Graphics Laboratory                                 M5 Max    ·    热帧中位数    ·    图示种子 9631",
            19,
            dim,
        )
    sheet.save(out)


def csvfile(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


SEEDS = (9631, 11969, 15473)
RECIPES = {"city": (16, 40), "scan": (16, 40), "hair": (10, 32), "texture": (20, 64)}
FACE = np.s_[235:516, 420:855]


def verify(path, backend, name, samples):
    data = read(path)
    if (data["w"], data["h"], data["scene"], data["backend"]) != (1280, 720, name, backend):
        raise ValueError(f"wrong scene, resolution or backend at {path}")
    if data["oidn"] or data["filtered"] != (name == "hair" and backend == "neo"):
        raise ValueError("unexpected filter")
    expected = [[s, seed, 4] for s in samples for seed in SEEDS] + [[512, 7919, 1]]
    actual = [[r["samples"], r["seed"], len(r["ms"])] for r in data["rows"]]
    if actual != expected or data["sweep"] != expected:
        raise ValueError(f"wrong sample counts or repetitions at {path}")
    if backend == "neo" and any(
        row["filtered"] != (name == "hair" and row["samples"] != 512) for row in data["rows"]
    ):
        raise ValueError("incorrect filter or reference")
    if backend == "cycles" and (not data["clean"] or not data["device"]):
        raise ValueError("wall time requires clean Cycles")
    return data


def compare(im, baseline, own, target):
    gate = quality(baseline, target)
    local = quality(im, own)
    common = quality(im, target)
    metrics = {"own_pass": passed(local, gate), "common_pass": passed(common, gate)}
    for prefix, vals in [("", local), ("common_", common), ("c_", gate)]:
        for key, val in zip(["psnr", "ssim", "detail"], vals):
            metrics[prefix + key] = val
    return metrics


def low_mae(arr, reference):
    return 255 * np.abs(uniform_filter(arr, (9, 9, 1))[FACE] - reference).mean()


def face_sheet(out, native, cycles):
    """Matched face crops at 2x. The final row uses raw converged references."""
    sheet = Image.new("RGB", (1864, 2120), "#101820")
    draw = ImageDraw.Draw(sheet)
    put(draw, (48, 32), "毛发    /    右脸暗部与长绒边缘    ·    200%", 35, bold=True)
    put(draw, (48, 96), "NeoBlender", 26, "#7fe4cc", True)
    put(draw, (946, 96), "Cycles", 26, bold=True)
    pairs = [(10, 16, SEEDS[0]), (32, 32, SEEDS[0]), (512, 512, 7919)]
    for j, (n, c, seed) in enumerate(pairs):
        y = 150 + 650 * j
        for col, (folder, spp, letter) in enumerate([(native, n, "n"), (cycles, c, "c")]):
            img = Image.open(folder / f"{letter}{spp}-{seed}.png").convert("RGB")
            tile = img.crop((420, 235, 855, 516)).resize((870, 562), Image.Resampling.NEAREST)
            x = 48 + col * 898
            sheet.paste(tile, (x, y))
            text = (
                f"主采样上限 {n}，间接光 2 次，空间滤波"
                if j < 2 and col == 0
                else f"{spp} spp    ·    无降噪"
            )
            put(draw, (x, y + 575), text, 23, "#b2c5d2")
    sheet.save(out / "hair-detail.png")


def first(rec):
    return rec["prep_ms"] + rec["rows"][0]["ms"][0]


def resources(native, cycles, first_footprint):
    # Prefer the competitor on memory. Use the union of build intervals in
    # each fresh process, then the median over processes, for GPU build cost.
    def reduce(records, reduce_max):
        reduce_mem = max if reduce_max else min
        return [
            reduce_mem(r["footprint"] for r in records),
            reduce_mem(r["metal"] for r in records),
            median(r["bvh_ms"] for r in records),
        ]

    ours = reduce(native, True)
    other = reduce(cycles, False)
    other[0] = min(other[0], first_footprint)
    result = {"resources": all(0 < a <= b for a, b in zip(ours, other))}
    for k, a, b in zip(("footprint", "metal", "build_ms"), ours, other):
        result[k] = a
        result["c_" + k] = b
    return result


def analyze(root, out, probe, oidn, frontier=None, checks=()):
    out.mkdir(exist_ok=True, parents=True)
    results, scores, controls, faces, builds = [], [], [], [], []
    grids = {16: [], 32: []}
    for name in SCENES:
        cpath, npath, ppath = root / name / "cycles", root / name / "neo", probe / name / "cycles"
        c = verify(cpath, "cycles", name, grids)
        n = verify(npath, "neo", name, RECIPES[name])
        measurements = {}
        for backend, initial in [("cycles", ppath), ("neo", npath)]:
            records = []
            for folder in [initial, *[q / name / backend for q in checks]]:
                log = read(folder)
                if (log["scene"], log["backend"], log["w"], log["h"], log.get("oidn", False)) != (
                    name,
                    backend,
                    1280,
                    720,
                    False,
                ):
                    raise ValueError("incompatible measurement")
                if backend == "cycles" and (log["device"] != c["device"] or log["version"] != c["version"]):
                    raise ValueError("wrong Cycles device or version")
                if backend == "neo" and log["filtered"] != n["filtered"]:
                    raise ValueError("wrong native filter")
                records.append(log)
                builds.append(
                    {
                        "scene": name,
                        "backend": backend,
                        "source": str(folder),
                        "bvh_ms": log["bvh_ms"],
                        "window_ms": log["window_ms"],
                        "cpu_wall_ms": log.get("build_wall_ms"),
                        "metal": log["metal"],
                        "footprint": log["footprint"],
                        "intervals": len(log["intervals"]),
                    }
                )
            measurements[backend] = records
        resource = resources(measurements["neo"], measurements["cycles"], c["first_footprint"])
        for label, path in [("cycles", cpath), ("neo", npath), ("probe", ppath)]:
            shutil.copyfile(path / "result.json", out / f"{name}-{label}.json")
        target, own = rgb(cpath / "c512-7919.png"), rgb(npath / "n512-7919.png")
        parity = quality(own, target)
        if name == "hair":
            low_target = uniform_filter(target, (9, 9, 1))[FACE]
        bounded = resource["resources"]
        hashes = {"c": set(), "n": set()}
        for tier, spp in zip(grids, RECIPES[name]):
            table = []
            for cy, row in zip(rows(cpath, "c"), rows(npath, "n"), strict=True):
                if cy["spp"] != tier:
                    continue
                x, y = rgb(row["path"]), rgb(cy["path"])
                for engine, im in [("c", y), ("n", x)]:
                    if im.shape != (720, 1280, 3):
                        raise ValueError("wrong size")
                    hashes[engine].add(hashlib.sha256(im.tobytes()).digest())
                info = dict(scene=name, c_spp=tier, **row, c_ms=cy["ms"], c_path=cy["path"])
                table.append(dict(**info, **compare(x, y, own, target)))
                if name == "hair":
                    faces.append(
                        dict(
                            **info,
                            **compare(x[FACE], y[FACE], own[FACE], target[FACE]),
                            low_mae=low_mae(x, low_target),
                            c_low_mae=low_mae(y, low_target),
                        )
                    )
            gate = all(r["own_pass"] and r["common_pass"] for r in table)
            if name == "hair":
                gate = gate and all(r["own_pass"] and r["common_pass"] for r in faces if r["c_spp"] == tier)
            timing = {k: median(r[k] for r in table) for k in ["ms", "c_ms", "trace_ms"]}
            speedup = timing["c_ms"] / timing["ms"]
            rec = dict(
                scene=name,
                c_spp=tier,
                spp=spp,
                filtered=n["filtered"],
                quality=gate,
                **timing,
                speedup=speedup,
                first_ms=first(n) if tier == 16 else None,
                c_first_ms=first(c) if tier == 16 else None,
                first_ratio=first(c) / first(n) if tier == 16 else None,
                **resource,
                ref_psnr=parity[0],
                ref_ssim=parity[1],
                ref_detail=parity[2],
                passed=gate and bounded and speedup >= 3,
            )
            print(name, tier, gate, round(speedup, 3), bounded, flush=True)
            results.append(rec)
            scores.extend(table)
            pair = [Image.open(table[0][k]).convert("RGB") for k in ["path", "c_path"]]
            grids[tier].append((name, rec, pair))
            wide = Image.new("RGB", (2560, 720))
            for col, im in enumerate(pair):
                wide.paste(im, (1280 * col, 0))
            wide.save(out / f"{name}-{tier}.png")
        if any(len(v) != len(SEEDS) * 2 for v in hashes.values()):
            raise ValueError("repeated output across different seeds or sample counts")
        if name == "hair":
            face_sheet(out, npath, cpath)
        if name == "hair" and frontier:
            low = []
            secondary = {r["seed"]: r for r in rows(cpath, "c") if r["spp"] == 32}
            extra = frontier / name / "neo"
            shutil.copyfile(extra / "result.json", out / "hair-frontier.json")
            if not read(extra)["filtered"]:
                raise ValueError("expected filtered frontier")
            for row in rows(extra, "n"):
                cy = secondary[row["seed"]]
                x, y = rgb(row["path"]), rgb(cy["path"])
                details = compare(x[FACE], y[FACE], own[FACE], target[FACE])
                low.append(
                    dict(
                        **row,
                        c_ms=cy["ms"],
                        **compare(x, y, own, target),
                        face_pass=details["common_pass"] and details["own_pass"],
                        face_common_detail=details["common_detail"],
                        face_c_detail=details["c_detail"],
                    )
                )
            csvfile(out / "frontier.csv", low)
        if oidn:
            control = oidn / name / "cycles"
            ref = rgb(ppath / "c128-8731.png")
            threshold = quality(rgb(ppath / "c16-41.png"), ref)
            for row in rows(control, "c"):
                q = quality(rgb(row["path"]), ref)
                controls.append(
                    dict(scene=name, **row, psnr=q[0], ssim=q[1], detail=q[2], passes=passed(q, threshold))
                )
            shutil.copyfile(control / "result.json", out / f"{name}-oidn.json")
    csvfile(out / "results.csv", results)
    csvfile(out / "quality.csv", scores)
    csvfile(out / "builds.csv", builds)
    csvfile(out / "face.csv", faces)
    if controls:
        csvfile(out / "oidn.csv", controls)
    for tier, images in grids.items():
        grid(out / f"comparison-{tier}.png", images)
        grid(out / f"details-{tier}.png", images, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--tag", default="r1")
    p.add_argument("--probe", default="final")
    p.add_argument("--oidn")
    p.add_argument("--frontier")
    p.add_argument("--checks", nargs="+", default=[])
    args = p.parse_args()
    analyze(
        ROOT / args.tag,
        args.output,
        ROOT / args.probe,
        ROOT / args.oidn if args.oidn else None,
        ROOT / args.frontier if args.frontier else None,
        [ROOT / q for q in args.checks],
    )
