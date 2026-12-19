"""Pre-delivery checks. Only proposal pixels and the two private renders enter this module."""

from common11 import b
from guard import compare, rgb, luma, tiles
from PIL import Image
import numpy as np

WITNESS = 111


def inspect_sources(sources):
    """Every full border plus a 4-pixel grid, including all GOP boundaries."""
    changes = []
    veto = set()
    flash = []
    borders = []
    prior = diff = None
    for i, src in enumerate(sources):
        a = rgb(src)
        bad = 0.0
        for view in (a, a.swapaxes(0, 1)):
            for side in (view, view[::-1]):
                edge = luma(side[0])
                inside = luma(side[1:5]).mean(0)
                bad = max(bad, float(np.mean((edge < 3) & (inside > 13))))
        borders.append(bad)
        if bad > 0.03:
            veto.add("lost_border")
        y = luma(a[::4, ::4])
        if i:
            delta = y - prior
            changes.append(float(np.abs(delta).mean()))
            if i >= 2:
                # Same-sign impulse relative to both neighbors. Average over
                # a 40 x 40 region to reject ordinary salt and pepper noise.
                impulse = np.minimum(diff, -delta)
                bright = float(np.maximum(impulse, 0).reshape(27, 10, 48, 10).mean((1, 3)).max())
                flash.append(bright)
                if bright > 32:
                    veto.add("bright_tile")
            diff = delta
        prior = y
    median = float(np.median(changes))
    if min(changes) <= max(0.002, 0.05 * median):
        veto.add("stationary_frame")
    if max(changes) > max(12, 6 * median):
        veto.add("cut")
    return dict(veto=sorted(veto), changes=changes, bright=flash, borders=borders, median=median)


def witness(fd, d, folder, sources, log):
    jobs = log["witness_jobs"] = []
    src = b.exact(fd, d, folder, WITNESS, 1, jobs, "sentinel")[0]
    dst = folder / "judge"
    job, _ = b.run(
        fd, [b.stock, d, "1920", "1080", "128", "ref", str(WITNESS), "1", dst], folder / "judge.log"
    )
    jobs.append(job)
    if job["code"]:
        return ["judge_failed"]
    with Image.open(dst / f"{WITNESS:03}.png") as im:
        ref = np.asarray(im.convert("RGB"))
    current, native = rgb(sources[WITNESS]), rgb(src)
    reasons, stats = compare(current, native, ref)
    err = np.abs(luma(current) - luma(ref)) - np.abs(luma(native) - luma(ref))
    stats.update(
        frame=WITNESS,
        roi_excess=float(err[270:810, 480:1440].mean()),
        p99_tile_excess=float(np.quantile(tiles(err), 0.99)),
        independent_sha=b.digest(dst / f"{WITNESS:03}.png"),
        stock_sha=b.digest(src[0]),
    )
    if stats["roi_excess"] > 0.04:
        reasons.append("centre_error")
    if stats["p99_tile_excess"] > 1:
        reasons.append("widespread_error")
    log["witness"] = stats
    return reasons
