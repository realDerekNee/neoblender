"""Unchanged full-film coordinates, unexposed linear energy and independent-seed grain."""

import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from references import base as old, root
from evidence import load, score, table, plate
from audit import rgb, offsets, crops
from noise import windows, weights, rms
from convergence import points

base = Path("target/vol6")
v = Path(__file__).parent
seeds = (1789, 8737)
regions = {"rose_feet": [("corner", 1320, 852, 12, 12)], **windows}


def cpu(out):
    rows = []
    for line in (base / "diag.txt").read_text().splitlines():
        if "STUDY " not in line:
            continue
        n, x, y, mask, spp, r, g, b = line.split("STUDY ")[1].split()
        bits = int(mask)
        rows.append(
            dict(
                scene=n,
                x=x,
                y=y,
                spp=spp,
                mode=bits,
                channels=bool(bits & 1),
                roulette_before=bool(bits & 2),
                skip_roulette=bool(bits & 4),
                uncapped=bool(bits & 8),
                skip_forward=bool(bits & 16),
                red=r,
                green=g,
                blue=b,
            )
        )
    assert len(rows) == 10
    table(out / "cpu.csv", rows)


def linear(out, tags):
    rows = []
    for n in ("rose_feet", "crescent", "perfume", "lantern", "kite"):
        x, y, ch = points[n]
        d = root / "hero" / n
        cy = [np.load(d / f"sample{k:03d}.npy", mmap_mode="r")[::-1] for k in range(8)]
        sources = [("R5", old / "converge" / n)] + [(tag, base / tag / "raw" / n) for tag in tags]
        if n == "rose_feet":
            sources.extend([(tag + "-fused", base / tag / "fusion" / n) for tag in tags])
        for tag, path in sources:
            if tag != "R5" and not (path / "ok").exists():
                continue
            raw = np.array(
                [
                    np.memmap(path / f"series-{k}.aov", mode="r", offset=8, shape=(128, 128, 3), dtype="<f4")
                    for k in range(4)
                ]
            )
            assert np.isfinite(raw).all() and raw.min() >= 0
            for rad in (0, 12, 36):
                sy = max(58, y - 952)
                crop = np.s_[y - rad : min(y + 12 + rad, 1080), x - rad : x + 12 + rad]
                a = raw[:, sy - rad : min(128, sy + 12 + rad), 58 - rad : 70 + rad]
                b = np.array([im[crop] for im in cy])
                assert a.shape[1:] == b.shape[1:]
                for j in range(3):
                    u, z = [im[..., j].mean((1, 2), dtype=np.float64) for im in (a, b)]
                    sd = (u.var(ddof=1) / 4 + z.var(ddof=1) / 8) ** 0.5
                    rows.append(
                        dict(
                            scene=n,
                            version=tag,
                            x=x - rad,
                            y=y - rad,
                            width=a.shape[2],
                            height=a.shape[1],
                            channel="RGB"[j],
                            spp=2048,
                            native=u.mean(),
                            cycles=z.mean(),
                            bias_pct=100 * (u.mean() / z.mean() - 1),
                            se=sd,
                            delta=u.mean() - z.mean(),
                            max_half_difference=abs(z[:4].mean() - z[4:].mean()),
                        )
                    )
                    if j == ch and (rad == 0 or n == "rose_feet"):
                        print(
                            n,
                            tag,
                            a.shape[2],
                            "RGB"[j],
                            *[round(v, 6) for v in (u.mean(), z.mean(), sd)],
                            round(rows[-1]["bias_pct"], 2),
                        )
    table(out / "linear.csv", rows)


def read_grain(folder, n, seeds):
    pair = [folder / str(seed) / n for seed in seeds]
    frames = [list(p.glob("*spp.png")) for p in pair]
    if not all(frames):
        return
    assert all(len(ps) == 1 for ps in frames)
    return [rgb(p[0]) for p in frames]


def describe(images, n, label, pair):
    a, b = images
    assert np.any(a != b)
    y = ((a - b) @ weights) / np.sqrt(2.0)
    hp = y - gaussian_filter(y, 0.94)
    ref = rgb(root / "hero" / n / "reference-2048.png")
    err = (a - ref) @ weights
    diff = err - gaussian_filter(err, 0.94)
    rows = []
    for name, x, z, w, h in regions[n] + [("frame", 0, 0, 1920, 1080)]:
        roi = np.s_[z : z + h, x : x + w]
        local = hp[roi]
        rows.append(
            dict(
                scene=n,
                version=label,
                seeds=pair,
                region=name,
                x=x,
                y=z,
                w=w,
                h=h,
                high_rms=rms(local),
                p99_abs=float(np.percentile(abs(local), 99)),
                rms=rms(y[roi]),
                edge_rms_vs_reference=rms(diff[roi]),
                mae=(abs(a[roi] - ref[roi]).mean() + abs(b[roi] - ref[roi]).mean()) * 0.5,
            )
        )
    return rows


def grain(out, tags):
    rows = []
    for n in ("crescent", "perfume"):
        for pair in [seeds, (6131, 23017)]:
            sources = [
                ("R4-208", Path("target/vol4/repeat/current")),
                ("R5-176", old / "sight176"),
                *[(tag, base / tag) for tag in tags],
            ]
            for label, path in sources:
                data = read_grain(path, n, pair)
                if not data:
                    continue
                results = describe(data, n, label, "/".join(map(str, pair)))
                rows.extend(results)
                for r in results[:-1]:
                    print(
                        label,
                        r["region"],
                        pair,
                        *[round(r[k], 4) for k in ("high_rms", "p99_abs", "edge_rms_vs_reference", "mae")],
                    )
    table(out / "noise.csv", rows)


def plates(out, tags):
    rows = []
    for n in ("crescent", "rose_feet", "perfume", "lantern", "kite"):
        ref = root / "hero" / n / "reference-2048.png"
        inputs = [("R5", old / "edition" / n / "035.png")] + [
            (tag, base / tag / n / "035.png") for tag in tags
        ]
        for tag, p in inputs:
            if not p.is_file():
                continue
            assert p.with_suffix(".nb").read_bytes() == inputs[0][1].with_suffix(".nb").read_bytes()
            ledger = load(p.parent / "cost.jsonl")
            (cost,) = [r for r in ledger if r["name"] == "035"]
            rows.append(
                dict(
                    scene=n,
                    version=tag,
                    ms=cost["total"],
                    first=cost["first"],
                    spp=cost["spp"],
                    **score(p, ref),
                    **{f"block_{k}": v for k, v in offsets(rgb(p), rgb(ref)).items()},
                )
            )
        if n not in ("rose_feet", "crescent") or not inputs[-1][1].exists():
            continue
        takes = [inputs[0][1], inputs[-1][1], ref]
        regs = (
            [(1098, 730, "右脚与高光"), (955, 467, "液面与侧壁")]
            if n == "rose_feet"
            else [(598, 530, "折面与玻璃边缘"), (1165, 902, "底座反射")]
        )
        groups = []
        for x, y, caption in regs:
            items = []
            for i, p in enumerate(takes):
                img = crops(p, (x, y, ""))
                dst = base / f"cut-{n}-{i}-{x}.png"
                img.save(dst)
                items.append((dst, f"{caption}    /    x {x}    y {y}", None))
            groups.append(items)
        title = "异形瓶    /    右脚与液面" if n == "rose_feet" else "凹月    /    玻璃折面"
        plate(
            out / f"{n}-200.png",
            title,
            "相同镜头、灯光与材质     ·     1920 × 1080     ·     局部 200% 最近邻，原图色值",
            ["第五轮    176 spp", "第六轮    176 spp", "Cycles    2048 spp 无降噪"],
            groups,
            (640, 356),
        )
    table(out / "studies.csv", rows)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    tags = sys.argv[2:]
    cpu(out)
    linear(out, tags)
    grain(out, tags)
    plates(out, tags)
