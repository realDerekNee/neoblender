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


def collect(name, w):
    path = base / str(w) / name
    rows = read(path)
    tag = candidate(name, w)
    ctrl = f"original-fdc-3072-{configs[name][1]}-42-1"
    timed = path / "cycles/full.json"
    if timed.exists():
        c = json.loads(timed.read_text())
        assert c["w"] == w and c["h"] == w * 9 // 16 and c["count"] == 8192 and not c["denoise"]
    else:
        assert json.loads((path / "cycles/combine.json").read_text())["spp"] == 8192
        c = {}
    trial = get(rows, tag)
    original = get(rows, ctrl)
    adaptive = get(rows, "cycles-adaptive")
    a = json.loads((path / "cycles/adaptive.json").read_text())
    assert abs(a["threshold"] - 0.01) < 1e-7 and a["denoise"]
    panel = {
        "name": name,
        "w": w,
        "stamp": "compare",
        "trials": [("原路径", ctrl), ("八层光子图" if name == "water" else "透射合并核", tag)],
    }
    second = {
        "name": name,
        "w": w,
        "stamp": "adaptive",
        "trials": [("Cycles 自适应", "cycles-adaptive"), *panel["trials"]],
        "full": False,
    }
    ms = float(trial["first"])
    row = {
        "scene": name,
        "w": w,
        "tag": tag,
        "cycles_ms": round(c["ms"], 2) if c else "",
        "adaptive_ms": adaptive["first"],
        "adaptive_seed": a["seed"],
        "adaptive42_ms": next((v["first"] for v in rows if v["tag"] == "cycles-adaptive42"), ""),
        "original_ms": original["first"],
        "ms": ms,
        "warm_ms": trial["warm"],
        "fixed_ratio": round(c["ms"] / ms, 3) if c else "",
        "adaptive_ratio": round(float(adaptive["first"]) / ms, 3),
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
            row[key + "_" + metric] = source[metric]
    return row, [panel, second]


def grid(rows, hd):
    # Native pixel excerpts. Width, height and ROI positions are fixed for both columns.
    tile = 512 if hd else 300
    h = 242 if hd else 170
    board, dr = sheet(64 + 3 * (tile + 12), 252 + 4 * (h + 64))
    text(dr, (28, 20), ("1920 × 1080" if hd else "原始分辨率") + "     /     透射与焦散", 28, bold=True)
    text(
        dr,
        (28, 73),
        "原像素局部    ·    左列为固定 8192    ·    右列倍数对比另测的 Cycles 自适应加降噪",
        18,
        muted,
    )
    for j, t in enumerate(("Cycles    8192", "原路径    ≤ 3072", "候选    ≤ 3072")):
        text(dr, (29 + j * (tile + 12), 126), t, 19, (ink, gold, teal)[j], True)
    for i, row in enumerate(rows):
        n, w = row["scene"], row["w"]
        path = base / str(w) / n
        ctrl = f"original-fdc-3072-{configs[n][1]}-42-1"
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
            tail = f"     {row['adaptive_ratio']:.2f}×" if j == 2 else ""
            text(dr, (xx, yy), lead + times[j] + tail, 18, (ink, gold, teal)[j])
            board.paste(openpng(file).crop((x0, y0, x0 + tile, y0 + h)), (xx, yy + 36))
    text(
        dr,
        (28, 190 + 4 * (h + 64)),
        "秒数为整帧首张，含建图与所选降噪。自适应 Cycles 的上限为 8192，阈值 0.010。",
        16,
        muted,
    )
    board.save(base / ("hd.png" if hd else "native.png"))


def main():
    measured = []
    manifest = []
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
    csvfile(base / "summary.csv", measured)
    (base / "selection.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
