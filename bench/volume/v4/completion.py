"""Check every rendered pair and measure unwarped frame differences before compression."""

import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from audit import blocks, rgb
from capture import film
from compare import products, digest
from evidence import load, table
from noise import weights, windows
from regions import old
from takes import samples


def verify(n, previous=old, current=film, current_samples=samples):
    result = []
    sources = [previous / n, current / n]
    stats = [load(p / "cost.jsonl") for p in sources]
    records = [{int(r["name"]): r for r in rows} for rows in stats]
    assert all(len(rows) == 60 and set(r) == set(range(60)) for rows, r in zip(stats, records))
    last = None
    for i in range(60):
        q, t = [r[i] for r in records]
        assert q["spp"] == samples[n] and t["spp"] == current_samples[n] and q["total"] > 0 and t["total"] > 0
        if n == "phone":
            assert q["minimum"] == t["minimum"] == 80
            assert q["effective"] == t["effective"]
        paths = [p / f"{i:03d}.png" for p in sources]
        assert paths[0].with_suffix(".nb").read_bytes() == paths[1].with_suffix(".nb").read_bytes()
        pair = [rgb(p) for p in paths]
        row = dict(
            scene=n,
            frame=i + 1,
            spp=t["spp"],
            effective=t.get("effective", t["spp"]),
            scene_sha=digest(paths[1].with_suffix(".nb")),
            sha256=digest(paths[1]),
            old_first=q["first"],
            first=t["first"],
            old_total=q["total"] * 0.001,
            total=t["total"] * 0.001,
            old_trace=q["trace"] * 0.001,
            trace=t["trace"] * 0.001,
            old_recon=q["denoise"] * 0.001,
            recon=t["denoise"] * 0.001,
            max_change=abs(pair[1] - pair[0]).max(),
            mean_change=abs(pair[1] - pair[0]).mean(),
            tiles=0,
            prev_hp=None,
            current_hp=None,
            region_tiles=0,
            region_prev_hp=None,
            region_current_hp=None,
        )
        # Use the same mask on both versions. Keep only lit, slow-changing
        # areas, without tracking motion. This is a flicker proxy, not noise.
        lum = np.stack([a @ weights for a in pair])
        if last is not None:
            center = (lum + last).mean(axis=0) * 0.5
            delta = lum - last
            mask = (blocks(center) > 20) & (blocks(center) < 230)
            for d in delta:
                mask &= blocks(abs(gaussian_filter(d, 2))) < 1.8
            assert mask.any()

            power = [blocks((d - gaussian_filter(d, 0.94)) ** 2) * 0.5 for d in delta]

            def measure(m, prefix):
                if m.any():
                    row[prefix + "tiles"] = int(m.sum())
                    for key, values in zip(("prev_hp", "current_hp"), power):
                        row[prefix + key] = float(np.sqrt(values[m].mean()))

            measure(mask, "")
            if n in windows:
                _, x, y, width, height = windows[n][0]
                # Same fixed wall/bright plume windows as the static seed pair.
                v, u = np.mgrid[6:1080:12, 6:1920:12]
                measure(mask & (u >= x) & (u < x + width) & (v >= y) & (v < y + height), "region_")
        last = lum
        result.append(row)
    assert len(set(r["sha256"] for r in result)) == 60
    return result


def summary(rows):
    name = rows[0]["scene"]
    result = []
    for key, mask in [
        ("all", rows),
        ("both_warm", [r for r in rows if not (r["old_first"] or r["first"])]),
    ]:
        times = np.array([[r[x] for r in mask] for x in ["old_total", "total"]])
        ratio = times[1] / times[0]
        result.append(
            dict(
                scene=name,
                group=key,
                count=len(mask),
                old_cold=sum(r["old_first"] for r in mask),
                cold=sum(r["first"] for r in mask),
                old_average=times[0].mean(),
                average=times[1].mean(),
                median_change_pct=100 * (np.median(ratio) - 1),
                mean_change_pct=100 * (times[1].sum() / times[0].sum() - 1),
                old_median=np.median(times[0]),
                median=np.median(times[1]),
                old_p95=np.percentile(times[0], 95),
                p95=np.percentile(times[1], 95),
                old_trace=np.mean([r["old_trace"] for r in mask]),
                trace=np.mean([r["trace"] for r in mask]),
            )
        )
    return result


def motion(rows, prefix=""):
    frames = [r for r in rows[1:] if r[prefix + "tiles"]]
    count = [r[prefix + "tiles"] for r in frames]
    values = np.array([[r[prefix + k] for r in frames] for k in ["prev_hp", "current_hp"]])
    rms = np.sqrt(np.average(values**2, axis=1, weights=count))
    return dict(
        scene=rows[0]["scene"],
        region=windows[rows[0]["scene"]][0][0] if prefix else "frame",
        pairs=len(frames),
        tiles=sum(count),
        prev_rms=rms[0],
        rms=rms[1],
        reduction_pct=100 * (1 - rms[1] / rms[0]),
        better=int((values[1] < values[0]).sum()),
        worse=int((values[1] > values[0]).sum()),
        max_pixel_difference=max(r["max_change"] for r in rows),
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["decode"]:
        import verification

        verification.film = film
        verification.decode(out)
    else:
        all_rows = []
        timings = []
        hp = []
        for name in sys.argv[2:] or products:
            frames = verify(name)
            timings.extend(summary(frames))
            hp.append(motion(frames))
            if name in windows:
                hp.append(motion(frames, "region_"))
            all_rows.extend(frames)
            print(name, timings[-2]["mean_change_pct"], timings[-1]["mean_change_pct"], hp[-1], flush=True)
        for k, rows in [("sequence", all_rows), ("cost", timings), ("temporal", hp)]:
            table(out / "proof" / (k + ".csv"), rows)
