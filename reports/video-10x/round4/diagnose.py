"""Post-export diagnostics. No region or reference data is passed to the renderer."""

import sys
import hashlib
import json
import numpy as np
from PIL import Image
from analyze import movie, take, reference, film, attempts, mean, luma, psnr, pairs, holdout, csvout
from capture import frames, budgets, tmp, here, sha


def regions():
    # Match round3/audit.py, including the order of the disjoint masks.
    y, x = np.ogrid[:1080, :1920]
    labels = np.select([y >= 640, (x >= 448) & (x < 688) & (y >= 320), x >= 1488], [1, 2, 3], default=0)
    job = tmp / "classroom-film"
    rows = []
    shots = attempts(job)
    for i in frames:
        ref = reference("classroom", i).astype("f")
        stock = take(movie("classroom", "base"), i).astype("f")
        base = abs(luma(stock - ref))
        for k in budgets:
            (s,) = [r for r in shots if not r["errors"] and r["first"] == i and r["probe"] == k]
            img = take(job / s["file"], 0).astype("f")
            err = abs(luma(img - ref))
            delta = ((img - ref) ** 2 - (stock - ref) ** 2).mean(2)
            union = np.zeros_like(err, dtype=bool)
            for a, b, w, h, n in s["surveys"][0]["regions"]:
                union[b : b + h, a : a + w] = True
            for j, name in enumerate(["rest", "front", "blinds", "right", "all"]):
                mask = labels == j if j != 4 else labels >= 0
                covered = mask & union
                uncovered = mask & ~union
                rows.append(
                    dict(
                        frame=i,
                        method=k,
                        region=name,
                        coverage=mean(union[mask]),
                        stock=mean(base[mask]),
                        auto=mean(err[mask]),
                        inside=mean(err[covered]) if covered.any() else None,
                        outside=mean(err[uncovered]) if uncovered.any() else None,
                        excess_sse=delta[mask].sum(dtype="f8"),
                        excess_sse_outside=delta[uncovered].sum(dtype="f8"),
                    )
                )
    csvout(here / "classroom-regions.csv", rows)


def integrity():
    # Check whether apparently successful stock renders actually differed.
    assert (tmp / "blind-film/result.json").exists()
    audit = json.loads((here / "blind-audit.json").read_text())
    old = json.loads((here / "blind-stock.json").read_text())
    assert sha(tmp / "blind-fine64.mp4") == old["sha256"]
    assert sha(movie("blind", "base")) == audit["sha256"]
    ids = {k + s for k in pairs + holdout for s in [0, 1]}
    rows = []
    for i, (a, b) in enumerate(
        zip(film(tmp / "blind-fine64.mp4"), film(movie("blind", "base")), strict=True)
    ):
        replaced = not audit["pieces"][i // 20]["file"].startswith("../")
        diff = a.astype("f") - b
        different = int(np.count_nonzero(np.any(diff != 0, axis=2)))
        assert not different or replaced
        row = dict(
            frame=i,
            replaced=replaced,
            changed_pixels=different,
            mae=mean(abs(luma(diff))),
            peak=int(np.max(abs(diff))),
            stock_initial=None,
            stock_verified=None,
            ref_initial=None,
            ref_verified=None,
            ref_changed=None,
            ref_mae=None,
        )
        if i in ids:
            ref = reference("blind", i)
            first = np.asarray(Image.open(tmp / "blind-ref256" / f"{i:03}.png").convert("RGB"))
            row.update(
                stock_initial=psnr(a.astype("f") - ref),
                stock_verified=psnr(b.astype("f") - ref),
                ref_initial=hashlib.sha256(first.tobytes()).hexdigest(),
                ref_verified=hashlib.sha256(ref.tobytes()).hexdigest(),
                ref_changed=int(np.count_nonzero(np.any(first != ref, axis=2))),
                ref_mae=mean(abs(luma(first.astype("f") - ref))),
            )
        rows.append(row)
    csvout(here / "integrity.csv", rows)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        {"classroom": regions, "blind": integrity}[name]()
