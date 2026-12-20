"""Show the numerically fastest accepted configurations, separately from the blind profile."""

from crops8 import hero, plate, table, Image, work
from pathlib import Path
import sys, csv
from measure import digest


def render(out):
    def read(filename):
        with (out / "proof" / filename).open() as f:
            return list(csv.DictReader(f))

    pairs = read("cost-ratios.csv")
    scores = read("scores.csv")
    panels, proof = [], []
    w, h = 236, 122
    for n, i, x, y, title in [
        ("phone", 16, 770, 254, "手机    /    F16"),
        ("stage", 36, 1312, 164, "舞台    /    F36"),
        ("stage", 36, 612, 768, "前景烟    /    F36"),
        ("perfume", 31, 866, 485, "香水    /    F31"),
    ]:
        plan = min(
            [r for r in pairs if r["scene"] == n], key=lambda r: (float(r["cycles_s"]), float(r["neo_s"]))
        )
        row = []
        for j, engine in enumerate(["cycles", "neo", "reference"]):
            if engine == "reference":
                p = hero(n, i)
                label = "2048    /    8 × 256"
            else:
                (sample,) = [
                    r
                    for r in scores
                    if r["scene"] == n
                    and int(r["frame"]) == i
                    and r["engine"] == engine
                    and r["setting"] == plan[engine]
                ]
                p = Path(sample["path"])
                assert (
                    "anonymous" not in str(p)
                    and digest(p) == sample["file_sha"]
                    and sample["numeric"] == "True"
                )
                label = (
                    title + "    ·    上限 " + sample["cap"]
                    if j == 0
                    else (
                        sample["minimum"] + " – " + sample["cap"]
                        if sample["minimum"] != sample["cap"]
                        else sample["cap"] + " 固定样本"
                    )
                )
            with Image.open(p) as im:
                assert im.size == (1920, 1080)
                z = (
                    im.convert("RGB")
                    .crop((x, y, x + w, y + h))
                    .resize((2 * w, 2 * h), Image.Resampling.NEAREST)
                )
            f = work / f"race-{n}-{i}-{x}-{j}.png"
            z.save(f)
            row.append((f, label, None))
            proof.append(
                dict(scene=n, frame=i, x=x, y=y, width=w, height=h, engine=engine, source=p, hash=digest(p))
            )
        panels.append(row)
    dest = out / "tiers-200.png"
    plate(
        dest,
        "三支片    /    刚过数值门槛的实测档位",
        "1080p 原图局部    ·    200% 最近邻    ·    前两列均已降噪    ·    香水的细闪另行验收",
        ["Cycles    /    自适应", "NeoBlender    /    第八轮", "Cycles    /    未降噪参考"],
        panels,
        (2 * w, 2 * h),
    )
    with Image.open(dest) as im:
        for k, row in enumerate(panels):
            for j, (f, _, _) in enumerate(row):
                x, y = 40 + j * (2 * w + 16), 170 + k * (2 * h + 74)
                assert im.crop((x, y, x + 2 * w, y + 2 * h)).tobytes() == Image.open(f).tobytes()
    table(out / "proof" / "tiers-200.csv", proof)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
