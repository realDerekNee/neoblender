"""Predict where stopping costs highlights. Offline only, no camera, film or reference used by allocation."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from paired_pacing import save
from product_linear import image
from scipy.ndimage import maximum_filter, minimum_filter
from trace_closeup import stat
from trace_cpu_film import ENV
from trace_flux import probe, refs, replay
from trace_glass_budget import WORK as FILTERS
from trace_sparse_cpu import WINDOW
from trace_walk_cpu import SEEDS, STOPS, WORK, H, W, X, read


def budget(p):
    n = 8
    keep = p[:, :, 0] == n
    keep[[0, -1], :] = False
    keep[:, [0, -1]] = False
    power = 0.0
    mean = 0.0
    for y in (-1, 0, 1):
        for x in (-1, 0, 1):
            if not (x or y):
                continue
            v = np.roll(p, (y, x), axis=(0, 1))
            keep &= (v[:, :, 0] == n) & (np.max(abs(v[:, :, 11:14]), -1) < 0.01 * n)
            power += v[:, :, 1]
            mean += v[:, :, 2:5] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    var = np.where(
        (mean < 0.064) | (64 * power > 4 * mean**2),
        64,
        np.where(64 * power > 2 * mean**2, 32, 16),
    )
    return np.where(keep, var, 0)


def stops(s):
    p = read(s, 8)
    tag = budget(p)
    finish = np.full((H, W), 96, np.int32)
    live = finish > 0
    for k in STOPS[1:-1]:
        q = read(s, k)
        err = (
            abs(q[..., 2:5] - 2 * q[..., 5:8]).sum(2)
            / k
            / (1e-4 + np.sqrt(np.maximum(q[..., 2:5].sum(2) / k, 0)))
        )
        conv = err < 0.375
        if k == 8:
            conv |= tag > 0
        retire = minimum_filter(conv | ~live, size=3)
        retire = np.where(tag > 0, k >= tag, retire)
        finish[live & retire] = k
        live &= ~retire
    yield "full", finish
    for limit in (80, 64, 48):
        yield f"max{limit}", np.minimum(finish, limit)
    # Use neighbours only. Leave weak glass at 64 to protect rare events.
    ring = np.ones((3, 3), bool)
    ring[1, 1] = False
    lum = (p[..., 2:5] @ np.array([0.2126, 0.7152, 0.0722], np.float32)) / 8
    hi = maximum_filter(lum, footprint=ring)
    lo = minimum_filter(lum, footprint=ring)
    pure = minimum_filter(p[..., 0] == 0, size=3)
    flat = (lo > 0.08) & (hi < 1.25 * lo) & pure
    for n in (32, 16):
        yield f"flat{n}", np.where(flat, np.minimum(finish, n), finish)
    yield "weak32", np.where((tag == 64) & (hi < 1), 32, finish)
    yield "weak16", np.where((tag == 64) & (hi < 1), 16, finish)
    yield "clear8", np.where((tag == 16) & (lo > 1) & (hi < lo * 1.3), 8, finish)
    yield "guard", np.where((tag > 0) & (hi > 1) & (lo < 0.7 * hi), 96, finish)


def balance(s):
    # Probe only neighbouring paths, keep primary mixtures and uncertain
    # transmission at their original ceilings. CPU sensitivity, no runtime feedback.
    p = read(s, 8)
    tag = budget(p)
    _, finish = next(stops(s))
    blank = p[..., 0] == 0
    clear = minimum_filter(blank, size=3)

    # Pure primary opaque rays around a transmissive scene include its glossy
    # reflection. Deliberately test *not* overspending on the noisy receiver.
    def alt(floor, ceiling, reflect):
        k = np.where(
            (tag > 0) & (tag < 64), np.where(tag == 16, floor, ceiling), finish
        )
        return np.where(clear, np.minimum(k, reflect), k)

    for b, c in [(32, 48), (48, 64), (64, 64)]:
        for f in (16, 32, 48):
            yield f"t{b}-{c}r{f}", alt(b, c, f)
    for f in (16, 32, 48):
        yield f"t16-32r{f}", alt(16, 32, f)
    # Protect the weak primary signal. Test the 3x3 neighbourhood of a
    # nominally signal-free receiver separately from areas carrying visible energy.
    ring = np.ones((3, 3), bool)
    ring[1, 1] = False
    lit = maximum_filter(p[..., 2:5].sum(-1), footprint=ring) > 0
    for f in (16, 32):
        yield f"t32-48lit{f}", np.where(lit, alt(32, 48, f), alt(32, 48, 64))


def guarded(s):
    tag = budget(read(s, 8))
    _, finish = next(stops(s))
    yield "old", finish
    ring = np.ones((3, 3), bool)
    ring[1, 1] = False
    for k in (16, 32, 48):
        p = read(s, k)
        clear = minimum_filter(p[..., 0] == 0, size=3, mode="constant", cval=0)
        receiver = maximum_filter(
            abs(p[:, :, 11:14]).max(-1) > 0.01 * k, footprint=ring
        )
        eligible = clear & ~receiver
        for floor, mid in ((16, 32), (32, 64), (48, 64), (64, 64)):
            fresh = np.where(tag == 16, floor, np.where(tag == 32, mid, finish))
            yield f"floor{floor}-{k}", np.where(eligible, np.minimum(fresh, k), fresh)


def run(root, balanced=False):
    import trace_walk_cpu as gen

    is_cdf = "cdf" in sys.argv
    if is_cdf:
        gen.WORK = gen.WORK.with_name("transport-r7-cdf")
    folder = root / "round127"
    folder.mkdir(exist_ok=True)
    is_guarded = "guarded" in sys.argv
    fine12 = "fine12" in sys.argv or is_guarded
    exe = WORK.parent / "gain_fine12" if fine12 else probe()
    target = refs(root)
    res = []
    for s in SEEDS:
        base = root / f"round109/perfume_glass/refMask_{s}"
        saved = np.stack(
            [
                np.fromfile(base / f"linear.{e}", "<f4").reshape(720, 1280, 3)
                for e in ("raw", "albedo", "normal")
            ]
        )
        cy = [
            image(root / f"round109/cycles/perfume_glass_{i}.f32", 1280, 720).astype(
                float
            )
            for i in SEEDS
        ]
        for name, k in (
            guarded(s) if is_guarded else balance(s) if balanced else stops(s)
        ):
            rgb = saved.copy()
            for stop in np.unique(k):
                z = read(s, stop)
                use = k == stop
                for f, m in enumerate([2, 8, 11]):
                    rgb[f, :, X : X + W][use] = z[:, :, m : m + 3][use] / stop
            with tempfile.TemporaryDirectory(dir=WORK) as tmp:
                p = Path(tmp)
                with (p / "raw.aov").open("wb") as f:
                    np.asarray([1280, 720], dtype="<u4").tofile(f)
                    rgb.tofile(f)
                rgb.tofile(p / "control.f32")
                subprocess.run(
                    [FILTERS / "filter", p, p, "true", "true"],
                    env={**ENV, "TRIAL_STEP": "64", "PROBE_AUX": "hdr"},
                    capture_output=True,
                    check=True,
                )
                net = image(p / "albedo_raw.f32", 1280, 720)
                _, (_, _, out) = replay(exe, rgb[0], rgb[2], net)
            region = out[WINDOW].astype(float)
            info = {
                "seed": s,
                "case": name,
                "extra_mpaths": np.sum(k - 8) / 1e6,
                "dark_pct": stat(region, target.mean(0))[0],
                "vs_raw_pct": stat(region, rgb[0][WINDOW].astype(float))[0],
                "raw_pct": stat(rgb[0][WINDOW].astype(float), target.mean(0))[0],
                "worst_crop_pct": max(abs(stat(region, r)[0]) for r in target),
                "worst_linear_pct": max(stat(out.astype(float), r)[1] for r in cy),
                "same_linear_pct": stat(out.astype(float), cy[SEEDS.index(s)])[1],
            }
            res.append(info)
            print(
                s,
                name,
                *(round(float(v), 3) for v in list(info.values())[2:]),
                flush=True,
            )
            save(
                folder
                / (
                    (
                        "cdf-"
                        if is_cdf
                        else "fine12-"
                        if fine12 and not is_guarded
                        else ""
                    )
                    + (
                        "guarded.csv"
                        if is_guarded
                        else "balance.csv"
                        if balanced
                        else "screen.csv"
                    )
                ),
                res,
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]), "balance" in sys.argv[2:])
