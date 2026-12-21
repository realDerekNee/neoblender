"""Recompute displayed streaks, noise and seed intervals solely from the delivered data."""

import sys, collections
from pathlib import Path
import numpy as np
from stages import glints, read8, win, rms
from intervals import load, save, welch
from measure import roi


def evaluate(top):
    p = top / "proof"
    imgs = top / "images"
    prev = top.parent / "NeoBlender-Volume-R11"
    reference = top.parent / "NeoBlender-Volume-R10/1080p/perfume/2048/16.png"
    if (top / "references/F16.png").exists():
        reference = top / "references/F16.png"
    rows = []
    for f in sorted(p.glob("f[0-9][0-9]-*.csv")):
        if not f.name.endswith("-runs.csv"):
            rows += load(f)
    save(p / "stage-seeds.csv", rows)
    cols = [
        "linear_R",
        "dR",
        "dG",
        "dB",
        "rmse",
        "display_R",
        "hf",
        "hf_error",
        "ref_hf",
        "col",
        "row",
        "n_mean",
    ]
    groups = collections.defaultdict(list)
    ref = load(p / "linear-reference.csv")
    for r in rows:
        groups[r["frame"], r["mode"], r["stage"], r["region"]].append(r)
    summary = []
    for (i, mode, stage, region), v in sorted(groups.items()):
        cycles = [float(r["R"]) for r in ref if r["region"] == region and r["frame"] == i]
        assert len(cycles) == 8
        c = {k: np.mean([float(r[k]) for r in v]) for k in cols}
        assert abs(c["linear_R"] - c["dR"] - np.mean(cycles)) < 2e-6
        interval = (
            welch([float(r["linear_R"]) for r in v], cycles)
            if len(v) > 1
            else dict(delta=c["dR"], se="", lo="", hi="", df="")
        )
        summary.append(
            dict(
                frame=i,
                mode=mode,
                stage=stage,
                region=region,
                n=len(v),
                cycles=np.mean(cycles),
                **c,
                **interval
            )
        )
    save(p / "stage-means.csv", summary)
    comparisons = [
        ("fixed", "raw", "fixed", "oidn"),
        ("adaptive", "raw", "adaptive", "oidn"),
        ("fixed", "oidn", "fixed", "final"),
        ("adaptive", "oidn", "adaptive", "final"),
        ("fixed", "raw", "adaptive", "raw"),
        ("fixed", "raw", "no-prior", "raw"),
        ("no-prior", "raw", "adaptive", "raw"),
    ]
    paired = []
    for i in ("16", "36"):
        for region in win:
            for old, sa, new, sb in comparisons:
                a, b = [
                    {r["seed"]: r for r in groups.get((i, m, s, region), [])}
                    for m, s in ((old, sa), (new, sb))
                ]
                shared = sorted(a.keys() & b.keys())
                if len(shared) < 2:
                    continue
                for c in ["linear_R", "rmse", "hf", "hf_error", "col"]:
                    diff = [float(b[x][c]) - float(a[x][c]) for x in shared]
                    paired.append(
                        dict(
                            frame=i,
                            region=region,
                            before=old + "-" + sa,
                            after=new + "-" + sb,
                            measure=c,
                            seeds=" ".join(shared),
                            **welch(diff)
                        )
                    )
    if paired:
        save(p / "stage-paired.csv", paired)
    runs = []
    identity = []
    for tag, path in [
        ("cycles-2048", reference),
        ("r11-fixed", prev / "images/rawPerfume/base.png"),
        ("r11-adaptive", prev / "images/activePerfume/base.png"),
    ]:
        local = top / "references" / (tag + ".png")
        im = read8(local if local.exists() else path)
        runs.extend(
            glints(im, dict(frame=16, seed="ref" if tag == "cycles-2048" else 0, mode=tag, stage="source"))
        )
        if tag.startswith("r11"):
            for im2 in sorted(imgs.glob("f16-0-*.png")):
                arr = read8(im2)
                res = arr.astype(np.int16) - im
                for name, region in dict(frame=(0, 0, 1920, 1080), **win).items():
                    z = roi(res, (0, 0, 1920, 1080), region)
                    identity.append(
                        dict(
                            older=tag,
                            newer=im2.stem,
                            region=name,
                            different=np.any(z != 0, axis=2).sum(),
                            max_abs=np.max(abs(z)),
                            rmse=rms(z),
                        )
                    )
    for group in sorted(imgs.glob("f16-*.png")):
        s, stage = group.stem.rsplit("-", 1)
        _, seed, mode = s.split("-", 2)
        runs.extend(glints(read8(group), dict(frame=16, seed=int(seed), mode=mode, stage=stage)))
    save(p / "glints.csv", runs)
    if identity:
        save(p / "identity.csv", identity)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
