"""Full-size, color-unaltered comparison plates with an independent Cycles holdout."""

import csv, json, sys
from pathlib import Path
from statistics import median
from PIL import Image, ImageDraw
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sheets import font
from score import pixels, metrics
from lease import root, canonical

names = {"phone": "穿雾光束 · 手机", "stage": "烟雾亮相 · 音箱", "perfume": "玻璃、液体与雾 · 香水"}
tiles = {
    "phone": [(763, 144), (955, 316)],
    "stage": [(1312, 164), (270, 524)],
    "perfume": [(677, 407), (806, 667)],
}


def load(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def table(p, rows):
    with p.open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def score(a, b):
    x, y = pixels(a), pixels(b)
    delta = 255.0 * (x - y)
    m = metrics(x, y)
    return dict(
        **m,
        p99=float(np.percentile(abs(delta), 99).round(2)),
        mae=float(abs(delta).mean().round(4)),
        bias_rgb=" / ".join(f"{i:.3f}" for i in delta.mean(axis=(0, 1))),
    )


def plate(dst, title, subtitle, labels, rows, size=None):
    w, h = size or (1920, 1080)
    margin = 40
    pad = 16
    canvas = Image.new(
        "RGB", (margin * 2 + (w + pad) * len(labels) - pad, 184 + (h + 74) * len(rows)), "#0d1015"
    )
    g = ImageDraw.Draw(canvas)

    def text(x, y, t, s, b=False, col="#f4f7fa"):
        g.text((x, y), t, font=font(s, b), fill=col)

    text(margin, 21, title, 34, True)
    text(margin, 78, subtitle, 20, col="#aebcca")
    for j, l in enumerate(labels):
        text(margin + (w + pad) * j, 129, l, 22, True, "#95ddce")
    for k, items in enumerate(rows):
        y = 170 + k * (h + 74)
        for j, (path, note, box) in enumerate(items):
            x = margin + (w + pad) * j
            im = Image.open(path).convert("RGB")
            if box is not None:
                im = im.crop((*box, box[0] + w, box[1] + h))
            if im.size != (w, h):
                im = im.resize((w, h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y))
            text(x, y + h + 14, note, 18, col="#bac9d5")
    canvas.save(dst, compress_level=3)


def front(out, name, src, spp):
    folder = root / "hero" / name
    full = folder / "reference-2048.png"
    assert Image.open(src).size == Image.open(full).size == (1920, 1080)
    half = folder / "reference-1024.png"
    second = folder / "holdout.png"
    rows = []
    for label, x, y in [
        ("NB vs 2048", src, full),
        ("NB vs A", src, half),
        ("B vs A", second, half),
        ("NB vs B", src, second),
        ("A vs B", half, second),
    ]:
        rows.append(dict(scene=name, pair=label, **score(x, y)))
    table(out / (name + "-pixels.csv"), rows)
    m = rows[0]
    labels = [
        f"NeoBlender    /    {spp} spp    +    OIDN Quality",
        "Cycles    /    2048 spp    ·    无降噪",
    ]
    title = names[name] + "     /     36    —    60"
    subtitle = (
        "1920 × 1080 原帧并排     ·     同一机位、材质和灯位     ·     AgX     ·     线性累加后统一显示"
    )
    nb = f"PSNR   {m['psnr']:.2f} dB      SSIM   {m['ssim']:.5f}      细节   {m['detail']:.2f} dB"
    cy = "8 组独立种子    ×    256 spp    /    Apple Metal"
    plate(out / (name + "-pair.png"), title, subtitle, labels, [[(src, nb, None), (full, cy, None)]])
    plate(
        out / (name + "-detail.png"),
        names[name] + "     /     原始像素",
        "裁切位置以左上角为原点     ·     局部未缩放     ·     两列同一坐标",
        labels,
        [[(p, f"x {x}    y {y}", (x, y)) for p in (src, full)] for x, y in tiles[name]],
        (640, 378),
    )
    print(name, m, flush=True)
    return rows


def summary(out, name):
    folder = root / "hero" / name
    ref = load(folder / "timings.jsonl")
    assert len(ref) == 8 and all(r["samples"] == 256 and r["net"] > 0 for r in ref)
    assert len({r["seed"] for r in ref}) == len(ref)
    movie = root / "film" / name
    cost = load(movie / "cost.jsonl")
    assert [r["name"] for r in cost] == [f"{i:03d}" for i in range(60)]
    assert len({r["spp"] for r in cost}) == 1
    # smoke_steps is a native quadrature setting. It cannot affect the VDB in Cycles.
    assert canonical(movie / "035.nb") == canonical(folder / (name + ".nb"))
    samples = cost[35]["spp"]
    if "minimum" in cost[35]:
        samples = f"{cost[35]['minimum']}–{samples}"
    rows = front(out, name, movie / "035.png", samples)
    table(out / (name + "-cycles.csv"), ref)
    table(out / (name + "-frames.csv"), cost)
    total = sum(r["net"] for r in ref)
    raw = sum(r["seconds"] for r in ref)
    a = sum(r["net"] for r in ref[:4])
    b = total - a
    t = cost[35]["total"] / 1000
    avg = sum(r["total"] for r in cost) / 60000
    med = median(r["total"] for r in cost) / 1000
    quality = all(
        rows[k][metric] >= rows[k + 1][metric] for k in (1, 3) for metric in ("psnr", "ssim", "detail")
    )
    return dict(
        scene=name,
        spp=samples,
        frame36_s=t,
        mean60_s=avg,
        median60_s=med,
        cycles2048_raw_s=raw,
        cycles2048_net_s=total,
        cycles_A_net_s=a,
        cycles_B_net_s=b,
        cost_ratio_2048=total / t,
        cost_ratio_1024=min(a, b) / t,
        both_holdouts=quality,
        **{k: v for k, v in rows[0].items() if k not in ("scene", "pair")},
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    result = [summary(out, n) for n in sys.argv[2:]]
    table(out / "results.csv", result)
