"""Use a 1080p subwindow with 112+ pixels of context for convergence only.
At the nominal 256 spp compare with the same pixels of the full output."""

from run12 import *
from intervals import save
from stages import rgb, imgs, rms
from PIL import Image
import numpy as np

rect = 912, 699, 336, 252
modes = ["fixed", "no-prior"]
seeds = [0, 8111]
counts = [256, 1024, 2048, 4096]
stages = ["raw", "oidn", "final"]


def trial(resume=False):
    cfg = root / "trend-region"
    cfg.write_text("glint 120 112 96 28\n")
    (folder / "trend").mkdir(exist_ok=True)
    with ticket("replication", 151) as r:
        from measure import body

        for i in range(0 if resume else 3):
            s = 310087 + i * 1327
            launch(
                r,
                "newwide" + str(i),
                [[36, f"n-{s}", 256, s, *body]],
                build="isolated",
                NB_BRANCH_LEDGER=1,
            )
        for mode in modes:
            jobs = [
                [16, f"w{seed}-{s}", s, seed, *rect] for seed in seeds for s in counts
            ]
            kwargs = dict(NB_PROBE_REGIONS=cfg, NB_ADAPTIVE="off")
            if mode == "no-prior":
                kwargs.update(NB_BRANCH_NO_PRIOR=1)
            if resume and mode == "fixed":
                d = root / "trend-fixed"
                assert "1 passed" in (d / "stdout").read_text()
            else:
                d = launch(
                    r, "trend-" + mode, jobs, gpu=True, build="amounts", **kwargs
                )
            log = [
                z
                for z in (d / "stderr").read_text().splitlines()
                if "nb: stages history=" in z
            ]
            # The renderer checkpoints long dispatches. A checkpoint has its own
            # launch and may disable the history. Retain actual launch records.
            assert len(log) >= len(jobs)
            if mode == "no-prior":
                assert not any("history=true" in z for z in log)
            (folder / "proof" / ("trend-history-" + mode + ".txt")).write_text(
                "\n".join(log) + "\n"
            )
    for m in modes:
        for seed in seeds:
            for s in counts:
                stem = f"w{seed}-{s}"
                for stage, sfx in zip(stages, ["raw.png", "oidn.png", "png"]):
                    src = root / ("trend-" + m) / (stem + "." + sfx)
                    dest = folder / "trend" / f"{m}-{stem}-{stage}.png"
                    assert not dest.exists()
                    shutil.move(src, dest)


def crop(p, full):
    with Image.open(p) as img:
        a = np.array(img.convert("RGB"))
    if full:
        return a[811:839, 1032:1128]
    assert a.shape == (252, 336, 3)
    return a[112:140, 120:216]


def compute():
    ref = crop(refs / "F16.png", True)
    truth = (ref @ rgb).max(0) >= 165
    rows = []
    for m in modes:
        for seed in seeds:
            for stage in stages:
                fixed = crop(imgs / f"f16-{seed}-{m}-{stage}.png", True)
                for s in counts:
                    a = crop(folder / "trend" / f"{m}-w{seed}-{s}-{stage}.png", False)
                    y = a @ rgb
                    lit = y.max(0) >= 165
                    d = np.diff(np.r_[0, lit.astype(int), 0])
                    start = np.flatnonzero(d == 1)
                    end = np.flatnonzero(d == -1)
                    rows.append(
                        dict(
                            mode=m,
                            seed=seed,
                            spp=s,
                            stage=stage,
                            lit=lit.sum(),
                            runs=len(end),
                            longest=max(end - start, default=0),
                            hit=(truth & lit).sum(),
                            extra=(~truth & lit).sum(),
                            miss=(truth & ~lit).sum(),
                            rmse=rms(a.astype(float) - ref),
                            vs_full_different=(
                                (a != fixed).any(2).sum() if s == 256 else ""
                            ),
                            vs_full_rmse=(
                                rms(a.astype(float) - fixed) if s == 256 else ""
                            ),
                        )
                    )
    save(folder / "proof/trend.csv", rows)


if __name__ == "__main__":
    if sys.argv[1] in ("run", "resume"):
        trial(sys.argv[1] == "resume")
    compute()
