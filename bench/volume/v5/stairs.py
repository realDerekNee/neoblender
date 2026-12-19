"""Reuse R4's ROI and threshold verbatim. Check gradient position as well as width."""

from pathlib import Path
import json, sys, shutil, hashlib
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter
from audit import crops
from evidence import plate, table
from references import base, root, v

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
old = root / "hero/flask-old"
src = old / "flask-old.nb"
assert (
    src.read_bytes()
    == (v.parent / "v3/flask.nb").read_bytes()
    == Path("target/vol3/film/flask/035.nb").read_bytes()
    == Path("target/vol4/flask_old/frame.nb").read_bytes()
)
ref = old / "reference-2048.png"
lens = (912, 480, 384, 256)
cases = [
    ("cycles2048", ref),
    ("cycles1024a", old / "reference-1024.png"),
    ("cycles1024b", old / "holdout.png"),
    ("raw128", Path("target/vol4/flask_old/frame_128spp.png")),
    ("original208", Path("target/vol3/film/flask/035.png")),
]
folder = base / "old-controls"
controls = [(n, folder / (n + ".png")) for n in ("original", "solid", "no-glow")]
if all(p.exists() for _, p in controls):
    cases.extend(controls)
rows = []


def longest(m):
    v = np.flatnonzero(np.diff(np.r_[False, m, False]))
    return max((v[1::2] - v[::2]), default=0)


for name, path in cases:
    im = Image.open(path).convert("RGB")
    x, y, w, h = lens
    if im.width == 1920:
        im = im.crop((x, y, x + w, y + h))
    assert im.size == (w, h), im.size
    f = gaussian_filter(np.asarray(im, np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32), 1.4)
    d = f[531 - y : 687 - y, 965 - x : 1215 - x] - f[527 - y : 683 - y, 965 - x : 1215 - x]
    widths = np.array([max(longest(q > 8), longest(q < -8)) for q in d])
    mask = widths >= 24
    if not rows:
        gold = d
        steps = mask
    row = dict(
        name=name,
        longest=int(widths.max()),
        rows24=int(mask.sum()),
        rows48=int((widths >= 48).sum()),
        shared_rows=int((steps & mask).sum()),
        correlation=float(np.corrcoef(gold.ravel(), d.ravel())[0, 1]),
        gradient_mae=float(abs(gold - d).mean()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    print(name, list(row.values())[1:-1])
    rows.append(row)
    im.resize((2 * w, 2 * h), Image.Resampling.NEAREST).save(base / (name + "-crop.png"))


def panels(names):
    return [
        [
            (
                base / (n + "-crop.png"),
                f'连续 ≥ 24 px 的行数  {row["rows24"]}     最宽  {row["longest"]} px',
                None,
            )
            for n in names
            for row in rows
            if row["name"] == n
        ]
    ]


plate(
    out / "flask-200.png",
    "旧异形瓶   /   保留原材质与矩形背光",
    "第三轮 · 第 36 帧     1920 × 1080 原图，右侧液体同一位置放大至 200%     |     x 912   y 480",
    ["NeoBlender 原始采样 128 spp", "NeoBlender 当时交付的 208 spp", "Cycles 2048 spp · 无降噪"],
    panels(["raw128", "original208", "cycles2048"]),
    (768, 512),
)
if len(cases) > 5:
    plate(
        out / "flask-control.png",
        "旧异形瓶   /   单变量光路对照",
        "全部用 Cycles 1024 spp 无降噪渲染，构图和几何不变，200% 最近邻。alpha = 1 仍保留玻璃折射。",
        ["原场景 · 两层 alpha 均为 0.25", "只改两层 alpha 为 1", "只关矩形背光 glow"],
        panels(["original", "solid", "no-glow"]),
        (768, 512),
    )
table(out / "stairs.csv", rows)
shutil.copyfile(ref, out / "flask-cycles-2048.png")
shutil.copyfile(cases[4][1], out / "flask-delivered.png")
shutil.copyfile(src, out / "flask-old.nb")
shutil.copyfile(old / "timings.jsonl", out / "flask-timings.jsonl")
