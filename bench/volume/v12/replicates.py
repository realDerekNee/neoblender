"""Disjoint 1024 spp halves of Cycles. Cross-products reject independent noise
in both reference and candidates in expectation. Report signed power, including
negative estimates. This is a diagnostic with two halves, not a pass threshold."""

from pathlib import Path
import sys, shutil, itertools
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from intervals import load, save
from visual_check import regions, read, coeff, crop, hp, rms


def supply(top):
    for f, name in [(16, "v5-perfume-16"), (36, "perfume")]:
        src = Path("target/vol2/hero") / name
        for which, s in [("A", "reference-1024"), ("B", "holdout")]:
            dest = top / f"references/F{f}-{which}.png"
            if not dest.exists():
                shutil.copyfile(src / (s + ".png"), dest)


def run(top):
    out = []
    overlap = []
    cmp = []
    for f in (16, 36):
        a, b, r = [
            read(top / f"references/F{f}{suffix}.png") for suffix in ["-A", "-B", ""]
        ]
        seeds = sorted(
            {
                v["seed"]
                for v in load(top / "proof/stage-seeds.csv")
                if int(v["frame"]) == f and v["mode"] == "fixed"
            }
        )
        for key, c in regions.items():
            y = lambda im: crop(im, c) @ coeff
            ya, yb, yr = y(a), y(b), y(r)
            if key == "glint" and f == 16:
                for k in (150, 165, 180, 195, 210, 225):
                    for shape in ["pixels", "columns"]:
                        aa, bb, cc = [
                            (x >= k).any(0) if shape == "columns" else x >= k
                            for x in (ya, yb, yr)
                        ]
                        overlap.append(
                            dict(
                                threshold=k,
                                unit=shape,
                                A=aa.sum(),
                                B=bb.sum(),
                                full=cc.sum(),
                                common=(aa & bb).sum(),
                                union=(aa | bb).sum(),
                                both_and_full=(aa & bb & cc).sum(),
                            )
                        )
        for mode, stage in itertools.product(
            ["fixed", "adaptive", "no-prior", "material", "marginal", "shared"],
            ["raw", "oidn", "final"],
        ):
            films = [top / f"images/f{f}-{s}-{mode}-{stage}.png" for s in seeds]
            films = [read(src) for src in films if src.exists()]
            if len(films) < 2:
                continue
            for key, c in regions.items():
                y = lambda im: crop(im, c) @ coeff
                images = list(map(y, films))
                ya, yb = y(a), y(b)
                for label, project in [
                    ("hf", lambda z: z - gaussian_filter(z, 1.0)),
                    ("col", lambda z: hp(z.mean(0))),
                    ("row", lambda z: hp(z.mean(1))),
                ]:
                    ca, cb = map(project, (ya, yb))
                    gold = (ca * cb).mean()
                    q = np.stack(list(map(project, images)), 0)
                    predicted = (q.mean(0) * (ca + cb) * 0.5).mean()
                    residual = np.mean(
                        [
                            (q[i] - ca) * (q[j] - cb)
                            for i, j in itertools.permutations(range(len(images)), 2)
                        ]
                    )
                    corr = np.mean(
                        [
                            np.mean(q[i] * q[j])
                            for i, j in itertools.combinations(range(len(images)), 2)
                        ]
                    )
                    assert abs(corr - 2 * predicted + gold - residual) < 1e-7
                    out.append(
                        dict(
                            frame=f,
                            region=key,
                            mode=mode,
                            stage=stage,
                            term=label,
                            n=len(images),
                            ref_cross=gold,
                            neo_cross=corr,
                            fit=predicted,
                            residual_power=residual,
                            projection=predicted / gold if gold > 1e-9 else "",
                            ref_A_rms=rms(ca),
                            ref_B_rms=rms(cb),
                        )
                    )
            del films
    save(top / "proof/independent.csv", out)
    save(top / "proof/half-overlap.csv", overlap)


if __name__ == "__main__":
    top = Path(sys.argv[1])
    if len(sys.argv) > 2:
        supply(top)
    run(top)
