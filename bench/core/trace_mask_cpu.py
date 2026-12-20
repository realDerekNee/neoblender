"""Cross-fit a refill mask on CPU paths. No target or centre brightness in mask()."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trace_cpu_film as film
import trace_flux as flux
import trace_glass_budget as tape
from paired_pacing import save
from product_linear import image
from trace_closeup import stat
from trace_sparse_cpu import WINDOW

CROP = np.s_[41:110, 43:102]


def mask(p):
    # sum over neighbours explicitly to avoid cancellation for outliers
    n = 8
    keep = np.ones((128, 128), bool)
    keep[[0, -1], :] = False
    keep[:, [0, -1]] = False
    keep &= p[:, :, 0] == n
    sq = 0
    lm = 0
    for y in (-1, 0, 1):
        for x in (-1, 0, 1):
            if not (x or y):
                continue
            j = np.roll(p, (y, x), axis=(0, 1))
            keep &= (j[:, :, 0] == n) & (np.max(abs(j[:, :, 11:14]), -1) < 0.01 * n)
            sq += j[:, :, 1]
            lm += j[:, :, 2:5] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    # Coefficient of variation squared, pooled over 8x8 paths.
    budget = np.where(
        (lm < 0.064) | (64 * sq > 4 * lm**2), 64, np.where(64 * sq > 2 * lm**2, 32, 16)
    )
    return np.where(keep, budget, 0)


def simulate(root, d, s, exe, refs):
    old = root / f"round99/perfume_glass/ref48_{s}"
    r = np.stack(
        [
            np.fromfile(old / f"linear.{tag}", dtype="<f4").reshape(720, 1280, 3)
            for tag in ("raw", "albedo", "normal")
        ]
    ).astype("<f4")
    x, y, w, h = tape.RECT
    m = mask(tape.prefix(s, 8))
    rows = []
    for name in ("stored", "fixed48", "masked"):
        inp = r.copy()
        if name != "stored":
            for k in (16, 32, 48, 64):
                use = (
                    m == k if name == "masked" else np.full_like(m, k == 48, dtype=bool)
                )
                if use.any():
                    z = tape.prefix(s, k)
                    for v, id0 in enumerate((2, 8, 11)):
                        inp[v, y : y + h, x : x + w][use] = (
                            z[:, :, id0 : id0 + 3][use] / k
                        )
        with tempfile.TemporaryDirectory(dir=tape.WORK) as td:
            p = Path(td)
            with (p / "raw.aov").open("wb") as output:
                np.array([1280, 720], dtype="<u4").tofile(output)
                inp.tofile(output)
            inp.tofile(p / "control.f32")
            r1 = subprocess.run(
                [tape.WORK / "filter", p, p, "true", "true"],
                env={**film.ENV, "TRIAL_STEP": "64", "PROBE_AUX": "hdr"},
                capture_output=True,
                text=True,
                check=False,
            )
            (d / f"{s}-{name}.log").write_text(r1.stdout + r1.stderr)
            assert r1.returncode == 0, r1.stderr
            net = image(p / "albedo_raw.f32", 1280, 720)
            if name == "masked":
                np.savez_compressed(
                    tape.WORK / f"cache-{s}.npz", c=inp[0], n=inp[2], net=net
                )
            _, (_, _, out) = flux.replay(exe, inp[0], inp[2], net)
        raw, post = inp[0][WINDOW], out[WINDOW]
        row = {
            "seed": s,
            "mode": name,
            "mask": np.mean(m[CROP] > 0),
            "avg": m[CROP].mean(),
            "raw": stat(raw, refs.mean(0))[0],
            "final": stat(post, refs.mean(0))[0],
            "delta": stat(post, raw)[0],
            "max_abs": max(abs(stat(post, a)[0]) for a in refs),
        }
        print(s, name, *[round(v, 4) for v in list(row.values())[2:]], flush=True)
        rows.append(row)
        np.savez_compressed(d / f"{s}-{name}.npz", m=m[CROP], raw=raw, out=post)
    return rows


def main(root):
    d = root / "round108"
    exe = flux.probe()
    rows = []
    for s in tape.SEEDS:
        rows += simulate(root, d, s, exe, flux.refs(root))
        save(d / "screen.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
