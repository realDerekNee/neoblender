"""Pair each film with its own continuous 8192 render, baseline and independent test frame."""

import json

from glass_score import folder, regions
from glass_sheets import (
    base,
    get,
    gold,
    ink,
    label,
    muted,
    openpng,
    read,
    render,
    sheet,
    size,
    teal,
    text,
)
from run import out
from score import csvfile

# Frozen before the first HD frame. Avoid adjusting thresholds to the new reference.
configs = {
    "ring": ("studio.t", 2),
    "perfume_glass": ("studio.t.p", 3),
    "whisky": ("studio.t", 10),
    "water": ("cascade.d.n1440.s4.k262144", 5),
}


def candidate(name, w):
    method, tol = configs[name]
    if w == 1920:
        return f"{method}-{'st7' if name == 'water' else 'st9'}-3072-{tol}-42-1"
    if name == "water":
        return "cascade.d.n1152.s3.k131072-st2-3072-5-42-3"
    return f"{method}-st9-3072-{tol}-42-{2 if name == 'ring' else 3}"


def collect(name, w, revised=False):
    path = base / str(w) / name
    rows = read(path)
    tag = candidate(name, w)
    tol = configs[name][1]
    updated = revised and name == "ring"
    if updated:
        tol = 6
        tag = f"studio.t-p5-3072-{tol}-42-{1 if w == 1920 else 2}"
    ctrl = f"original-fdc-3072-{tol}-42-1"
    timed = path / "cycles/full.json"
    if timed.exists():
        c = json.loads(timed.read_text())
        assert c["w"] == w and c["h"] == w * 9 // 16 and c["count"] == 8192 and not c["denoise"]
    else:
        assert json.loads((path / "cycles/combine.json").read_text())["spp"] == 8192
        c = {}
    trial = get(rows, tag)
    original = get(rows, ctrl)
    file = path / "cycles/adaptive.json"
    a, adaptive = {}, {}
    if file.is_file():
        adaptive = get(rows, "cycles-adaptive")
        a = json.loads(file.read_text())
        assert abs(a["threshold"] - 0.01) < 1e-7 and a["denoise"]
    panel = {
        "name": name,
        "w": w,
        "stamp": "revised" if updated else "compare",
        "trials": [("原路径", ctrl), ("八层光子图" if name == "water" else "透射合并核", tag)],
    }
    second = {
        "name": name,
        "w": w,
        "stamp": "revised-adaptive" if updated else "adaptive",
        "trials": [("Cycles 自适应", "cycles-adaptive"), *panel["trials"]],
        "full": False,
    }
    ms = float(trial["first"])
    row = {
        "scene": name,
        "w": w,
        "tag": tag,
        "control_tag": ctrl,
        "adaptive_tile": a.get("auto_tile", ""),
        "fixed_tile": c.get("auto_tile", ""),
        "cycles_ms": round(c["ms"], 2) if c else "",
        "adaptive_ms": adaptive.get("first", ""),
        "adaptive_seed": a.get("seed", ""),
        "adaptive42_ms": next((v["first"] for v in rows if v["tag"] == "cycles-adaptive42"), ""),
        "original_ms": original["first"],
        "ms": ms,
        "warm_ms": trial["warm"],
        "fixed_ratio": round(c["ms"] / ms, 3) if c else "",
        "adaptive_ratio": round(float(adaptive["first"]) / ms, 3) if adaptive else "",
        "original_ratio": round(float(original["first"]) / ms, 3),
    }
    for key, source in (("candidate", trial), ("original", original), ("adaptive", adaptive)):
        for metric in (
            "psnr",
            "ssim",
            "subject",
            "receiver",
            "subject_contrast",
            "receiver_contrast",
            "subject_p99",
            "receiver_p99",
            "subject_bias",
            "receiver_bias",
        ):
            row[key + "_" + metric] = source.get(metric, "")
    return row, [panel, second] if adaptive else [panel]


def grid(rows, hd, revised=False):
    # Native pixel excerpts. Width, height and ROI positions are fixed for both columns.
    tile = 512 if hd else 300
    h = 242 if hd else 170
    board, dr = sheet(64 + 3 * (tile + 12), 252 + 4 * (h + 64))
    scan = "1920 × 1080" if hd else "原始分辨率"
    caption = "钻戒另测 0.006" if revised else "原定采样档"
    text(dr, (28, 20), f"{scan}     /     透射与焦散      ·      {caption}", 28, bold=True)
    text(
        dr,
        (28, 73),
        "原像素局部    ·    左列为固定 8192    ·    右侧两列为渲染时间和对左列整图的 PSNR",
        18,
        muted,
    )
    for j, t in enumerate(("Cycles    8192", "原路径    ≤ 3072", "候选    ≤ 3072")):
        text(dr, (29 + j * (tile + 12), 126), t, 19, (ink, gold, teal)[j], True)
    for i, row in enumerate(rows):
        n, w = row["scene"], row["w"]
        path = base / str(w) / n
        ctrl = row["control_tag"]
        r = read(path)
        src = folder(n, w) / "ref.png"
        if not src.exists():
            src = folder(n, w) / "full.png"
        loc = regions(n, w)[int(n == "water")]
        y0 = min(w * 9 // 16 - h, max(0, (loc[1] + loc[3] - h) // 2))
        x0 = max(0, (loc[0] + loc[2] - tile) // 2)
        yy = 174 + i * (h + 64)
        times = [
            f"{float(row[k]) / 1000:.3f} s" if row[k] else "分段合成"
            for k in ("cycles_ms", "original_ms", "ms")
        ]
        for j, file in enumerate([src, out / get(r, ctrl)["png"], out / get(r, row["tag"])["png"]]):
            xx = 28 + j * (tile + 12)
            lead = label[n] + "   " if j == 0 else ""
            tail = ""
            if j:
                key = "original_psnr" if j == 1 else "candidate_psnr"
                tail = f"     {float(row[key]):.2f} dB"
            text(dr, (xx, yy), lead + times[j] + tail, 18, (ink, gold, teal)[j])
            board.paste(openpng(file).crop((x0, y0, x0 + tile, y0 + h)), (xx, yy + 36))
    text(
        dr,
        (28, 190 + 4 * (h + 64)),
        "秒数为整帧首张，含建图与所选降噪。分段合成图只参与画质评价，时间不相加。",
        16,
        muted,
    )
    board.save(base / (("revised-" if revised else "") + ("hd.png" if hd else "native.png")))


def main():
    measured = []
    manifest = []
    revised = []
    for hd in (False, True):
        selection = []
        for name in configs:
            w = 1920 if hd else size(name)[0]
            row, panels = collect(name, w)
            for panel in panels:
                render(**panel)
            measured.append(row)
            manifest.extend(panels)
            selection.append(row)
        grid(selection, hd)
        width = 1920 if hd else size("ring")[0]
        path = base / str(width) / "ring"
        if any(row["tag"] == "original-fdc-3072-6-42-1" for row in read(path)):
            row, panels = collect("ring", width, True)
            for panel in panels:
                render(**panel)
            manifest.extend(panels)
            followup = [row, *[r for r in selection if r["scene"] != "ring"]]
            grid(followup, hd, True)
            revised.extend(followup)
    csvfile(base / "revised.csv", revised)
    csvfile(base / "summary.csv", measured)
    (base / "selection.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
