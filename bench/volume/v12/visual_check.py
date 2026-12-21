"""Independent PNG checks. Requires only numpy, Pillow, scipy and intervals.py.
Use the delivered directory, not the bench or the renderer."""

from pathlib import Path
import itertools, sys, json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from intervals import load, save, welch

glint = (1032, 811, 96, 28)
left = (714, 624, 256, 256)
lower = (872, 744, 384, 256)
body = (720, 690, 244, 124)
bottle = (584, 64, 752, 984)
coeff = np.array([0.2126, 0.7152, 0.0722])
regions = dict(glint=glint, left=left, lower=lower, body=body, bottle=bottle)


def read(path):
    with Image.open(path) as im:
        assert im.size == (1920, 1080)
        return np.array(im.convert("RGB"))


def crop(a, region):
    x, y, w, h = region
    return a[y : y + h, x : x + w]


def rms(z):
    return np.sqrt(np.mean(z.astype(float) ** 2))


def hp(z):
    return z - gaussian_filter1d(z, 6.0)


def runs(lit):
    d = np.diff(np.r_[0, lit.astype(int), 0])
    ix = np.flatnonzero(d == 1)
    end = np.flatnonzero(d == -1)
    return len(ix), int(max(end - ix, default=0))


def score(d):
    proof = d / "proof"
    out = []
    masks = []
    checks = []
    tracking = []
    coherent = []
    for f in (16, 36):
        reference = read(d / f"references/F{f}.png")
        rv = crop(reference, glint) @ coeff
        col = {}
        for seed in sorted(
            {
                int(r["seed"])
                for r in load(proof / "stage-seeds.csv")
                if int(r["frame"]) == f and r["mode"] == "fixed"
            }
        ):

            def path(mode, stage):
                return d / f"images/f{f}-{seed}-{mode}-{stage}.png"

            for stage in ("raw", "oidn", "final"):
                variants = {}
                for m in ("adaptive", "no-prior", "fixed", "marginal", "shared"):
                    if path(m, stage).exists():
                        variants[m] = read(path(m, stage))
                for m, a in variants.items():
                    key = dict(frame=f, seed=seed, mode=m, stage=stage)
                    if stage == "raw" and path("plain-" + m, stage).exists():
                        plain = read(path("plain-" + m, stage))
                        assert np.array_equal(a, plain)
                        checks.append(
                            dict(
                                **key,
                                region="full",
                                test="plain",
                                pixels=a.shape[0] * a.shape[1],
                                different=0,
                                max_abs=0,
                            )
                        )
                    if m == "adaptive" and "no-prior" in variants:
                        for name, rect in regions.items():
                            z = crop(a, rect).astype(int) - crop(
                                variants["no-prior"], rect
                            )
                            checks.append(
                                dict(
                                    **key,
                                    region=name,
                                    test="stop",
                                    pixels=z.shape[0] * z.shape[1],
                                    different=np.any(z != 0, axis=2).sum(),
                                    max_abs=np.abs(z).max(),
                                )
                            )
                    if f == 16:
                        y = crop(a, glint) @ coeff
                        for t in [150, 165, 180, 195, 210, 225]:
                            lit = y.max(0) >= t
                            truth = rv.max(0) >= t
                            count, long = runs(lit)
                            masks.append(
                                dict(
                                    **key,
                                    threshold=t,
                                    lit=lit.sum(),
                                    runs=count,
                                    longest=long,
                                    hit=(truth & lit).sum(),
                                    miss=(truth & ~lit).sum(),
                                    extra=(lit & ~truth).sum(),
                                    exact_pixel_hits=((rv >= t) & (y >= t)).sum(),
                                )
                            )
                    for name, roi in regions.items():
                        y = crop(a, roi) @ coeff
                        b = crop(reference, roi) @ coeff
                        hf = y - gaussian_filter(y, 1.0)
                        ref = b - gaussian_filter(b, 1.0)
                        cx = hp((y - b).mean(0))
                        cy = hp((y - b).mean(1))
                        col.setdefault((name, m, stage), []).append(cx)
                        out.append(
                            dict(
                                **key,
                                region=name,
                                rmse_y=rms(y - b),
                                hf=rms(hf),
                                ref_hf=rms(ref),
                                hf_error=rms(hf - ref),
                                hf_transfer=np.sum(hf * ref) / np.sum(ref**2),
                                col=rms(cx),
                                row=rms(cy),
                            )
                        )
                del variants
        for (region, m, s), v in col.items():
            a = np.asarray(v)
            if len(v) > 1:
                dot = np.mean(
                    [np.corrcoef(x, y)[0, 1] for x, y in itertools.combinations(v, 2)]
                )
                coherent.append(
                    dict(
                        frame=f,
                        region=region,
                        mode=m,
                        stage=s,
                        n=len(v),
                        avg_col=np.mean([rms(x) for x in a]),
                        avg_signal_col=rms(a.mean(0)),
                        seed_pair_corr=dot,
                    )
                )
    for k, tab in [
        ("pixel-cases", checks),
        ("visual", out),
        ("glint-hits", masks),
        ("coherence", coherent),
    ]:
        if tab:
            save(proof / (k + ".csv"), tab)

    stats = []
    for k in ["lit", "runs", "longest", "hit", "extra", "miss"]:
        for t in (150, 165, 180, 195, 210, 225):
            for m in ("fixed", "no-prior", "adaptive", "marginal", "shared"):
                for s in ("raw", "oidn", "final"):
                    v = [
                        r[k]
                        for r in masks
                        if (r["mode"], r["stage"], r["threshold"]) == (m, s, t)
                    ]
                    if v:
                        stats.append(
                            dict(
                                threshold=t,
                                metric=k,
                                mode=m,
                                stage=s,
                                n=len(v),
                                mean=np.mean(v),
                                low=min(v),
                                high=max(v),
                            )
                        )
    save(proof / "glint-summary.csv", stats)


if __name__ == "__main__":
    score(Path(sys.argv[1]))
