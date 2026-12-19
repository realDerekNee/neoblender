"""Independent high-sample checks of head/tail framing and time. No interpolation."""

from pathlib import Path
import sys
from lease import root, reference, canonical
from products import shot


def ensure(name, index):
    # Derive each endpoint directly from the same recipe as volume_frames.
    key = f"{name}-{index+1:02d}"
    p = root / (key + ".nb")
    text = shot(name, index / 59)
    if p.exists() and p.read_text() != text:
        raise ValueError(p)
    p.write_text(text)
    reference(key, 1920, 256, 4, "check")


def report(dest):
    from evidence import plate, score, table, load, names

    scores = []
    for name in ("phone", "perfume", "stage"):
        rows = []
        spans = load(root / "film" / name / "cost.jsonl")
        for n in (0, 59):
            key = f"{name}-{n+1:02d}"
            ref = root / "check" / key / "reference-1024.png"
            nb = root / "film" / name / f"{n:03d}.png"
            assert canonical(ref.parent / (key + ".nb")) == canonical(nb.with_suffix(".nb"))
            times = load(ref.parent / "timings.jsonl")
            assert len({t["seed"] for t in times}) == 4 and all(t["samples"] == 256 for t in times)
            table(dest / f"{key}-cycles.csv", times)
            sec = sum(t["net"] for t in times)
            native = spans[n]["total"] / 1000.0
            m = score(nb, ref)
            scores.append(dict(scene=name, frame=n + 1, native=native, cycles=sec, ratio=sec / native, **m))
            rows.append(
                [
                    (
                        nb,
                        f"{n+1:02d}    /    {native:.3f} 秒    /    {m['psnr']:.2f} dB    /    SSIM {m['ssim']:.4f}",
                        None,
                    ),
                    (ref, f"{n+1:02d}    /    {sec:.2f} 秒    /    耗时比 {sec/native:.1f} 倍", None),
                ]
            )
        plate(
            dest / f"{name}-ends.png",
            names[name] + "    /    起幅与落幅",
            "1920 × 1080 渲染     ·     图像等比缩小     ·     指标取完整原帧     ·     耗时比独立于主观验收",
            ["NeoBlender 成片", "Cycles    /    1024 spp  无降噪"],
            rows,
            (960, 540),
        )
    table(dest / "bookends.csv", scores)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(Path(sys.argv[2]))
    else:
        for s in sys.argv[1:]:
            for frame in (0, 59):
                ensure(s, frame)
