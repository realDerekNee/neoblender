"""Compare full-frame glints with adaptive Cycles/OIDN borders. Never use these as speed samples."""

from crops8 import *
from inspect_stages import glass
from peaks import peaks, pair


def render(out, tag):
    w, h = 114, 124
    all_rows = []
    metrics = []
    for i in [6, 31, 36]:
        n = "perfume"
        box = glass[n, i]
        x, y, width, height = box
        left, top = x + width // 2 - w // 2, y + height // 2 - h // 2
        ref = hero(n, i)
        pts = peaks(ref, box)
        a, b = [peaks(hero(n, i, f), box) for f in ["reference-1024.png", "holdout.png"]]
        m = pair(a, b, 1)
        confirmed = (a[m[:, 0]] + b[m[:, 1]]) / 2
        row = []
        for j, (src, p) in enumerate(
            [
                ("reference", ref),
                ("oidn-2048", base / f"glint-crops/{i}-2048-25.png"),
                ("native", base / tag / "study" / n / f"{i-1:03d}.png"),
            ]
        ):
            dx, dy = (864, 288) if j == 1 else (0, 0)
            z = patch(p, left - dx, top - dy, w, h)
            f = work / f"line-{i}-{j}.png"
            Image.fromarray(z.astype("uint8")).resize((w * 2, h * 2), Image.Resampling.NEAREST).save(f)
            peak = peaks(p, (x - dx, y - dy, width, height))
            hits = len(pair(peak, confirmed, 1))
            row.append((f, f"F{i:02d}    /    {len(peak)} 个峰", None))
            metrics.append(
                dict(
                    frame=i,
                    renderer=src,
                    peaks=len(peak),
                    match=len(pair(peak, pts, 1)),
                    two_halves=len(confirmed),
                    repeated=hits,
                    path=p,
                )
            )
        all_rows.append(row)
    table(out / "proof" / "sparkle.csv", metrics)
    plate(
        out / "sparkle-200.png",
        "竖边细闪    /    200%",
        "局部诊断    ·    中列开自适应，阈值 0.0025    ·    不计时",
        ["Cycles 2048 原始", "2048 上限 + OIDN", "第八轮成图"],
        all_rows,
        (2 * w, 2 * h),
    )


if __name__ == "__main__":
    render(Path(sys.argv[1]), sys.argv[2])
