"""Report full-frame and material detail errors at each actual film resolution."""

import json
import sys
from pathlib import Path

import numpy as np
from run import out, size
from scipy.ndimage import gaussian_filter, uniform_filter
from score import boxes, csvfile, db, load, roi

base = out / "glass"


def folder(name, width):
    return out / "reference" / name if width == size(name)[0] else base / str(width) / name / "cycles"


def fixed_film(cy):
    """Only admit completed Cycles renders. A discarded run can leave a valid PNG."""
    if (cy / "combine.json").is_file() and (cy / "ref.png").is_file():
        return cy / "ref.png"
    if (cy / "full.json").is_file() and (cy / "full.png").is_file():
        return cy / "full.png"
    return None


def regions(name, width):
    scale = width / size(name)[0]
    return [tuple(round(x * scale) for x in box) for box in boxes[name]]


def evaluate(name, w, ref, y):
    assert ref.shape == y.shape == (w * 9 // 16, w, 3)
    delta = y - ref
    e = np.mean(delta**2, axis=-1)
    # Use a fixed pixel scale at both resolutions. No resize or reference denoising.
    edge = np.mean((ref - uniform_filter(ref, (3, 3, 1))) ** 2, axis=-1)
    thin = edge >= np.quantile(edge, 0.9)
    scores = {"psnr": db(e), "edge": db(e[thin])}
    low = gaussian_filter(delta, (1.5, 1.5, 0))
    scores["low"] = db(low**2)
    for label, box in zip(("subject", "receiver"), regions(name, w)):
        crop = roi(box)
        scores[label] = db(e[crop])
        scores[label + "_low"] = db(low[crop] ** 2)
        luma = low[crop] @ np.array([0.2126, 0.7152, 0.0722])
        scores[label + "_p99"] = round(float(np.quantile(abs(luma), 0.99) * 255), 4)
        scores[label + "_bias"] = round(float(luma.mean() * 255), 4)

    def avg(t):
        return uniform_filter(t, (7, 7, 1))

    ma, mb = avg(ref), avg(y)
    va, vb = (avg(ref * ref) - ma * ma) * (49 / 48), (avg(y * y) - mb * mb) * (49 / 48)
    cov = (avg(y * ref) - ma * mb) * (49 / 48)
    s = (2 * ma * mb + 1.0e-4) / (ma * ma + mb * mb + 1.0e-4) * (2 * cov + 9.0e-4) / (va + vb + 9.0e-4)
    scores["ssim"] = round(float(s[3:-3, 3:-3].mean(dtype=np.float64)), 7)
    return scores


def scan(path):
    for info in sorted(path.glob("*/results.json")):
        for row in json.loads(info.read_text()):
            yield (
                row["tag"],
                row["spp"],
                row["seed"],
                row["runs"],
                row["first_ms"],
                row.get("warm_ms") or "",
                Path(row["png"]),
            )
    for info in sorted(path.glob("cycles/*.json")):
        if info.stem.startswith(("band", "part")) or info.stem == "combine":
            continue
        v = json.loads(info.read_text())
        yield "cycles-" + info.stem, v["spp"], v["seed"], 1, v["ms"], "", info.with_suffix(".png")


def projection(name, w, ref, trial, halves):
    """Project luminance gradients onto the reference in both ROI axes.

    With independent half images the reference energy is noise corrected.
    Without them (a continuous 1080p run), the raw denominator is biased high.
    """
    result = {}
    for label, box in zip(("subject", "receiver"), regions(name, w)):

        def grad(im, box=box):
            y = im[roi(box)] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            return np.stack([y[2:, 1:-1] - y[:-2, 1:-1], y[1:-1, 2:] - y[1:-1, :-2]])

        g = grad(ref)
        denom = np.sum(grad(halves[0]) * grad(halves[1]) if halves else g * g, dtype=np.float64)
        result[label + "_contrast"] = round(
            np.sum(grad(trial) * g, dtype=np.float64) / max(denom, 1.0e-12), 6
        )
    return result


def rate(path):
    name = path.name
    w = int(path.parent.name)
    src = folder(name, w)
    target = fixed_film(src)
    if target is None:
        return
    ref = load(target)
    noise = {}
    halves = ()
    if target.name == "ref.png" and (src / "A.png").is_file() and (src / "B.png").is_file():
        halves = (load(src / "A.png"), load(src / "B.png"))
        delta = halves[0] - halves[1]
        noise = evaluate(name, w, ref, ref + delta / np.sqrt(np.float32(2)))
    rows = ([("split", 8192, 117, 0, 0, "", target)] if noise else []) + list(scan(path))
    for tag, n, seed, reps, first, warm, png in rows:
        if tag != "split" and png == target:
            continue
        im = load(png)
        result = noise if tag == "split" else evaluate(name, w, ref, im)
        sharpness = (
            projection(name, w, ref, im, halves)
            if tag != "split"
            else {"subject_contrast": "", "receiver_contrast": ""}
        )
        checks = [k for k in noise if not k.endswith("_bias")]
        misses = [k for k in checks if (result[k] - noise[k]) * (-1 if k.endswith("_p99") else 1) < 0]
        yield dict(
            scene=name,
            w=w,
            tag=tag,
            spp=n,
            seed=seed,
            runs=reps,
            first=round(first, 2),
            warm=round(warm, 2) if warm else "",
            **result,
            **sharpness,
            misses=" ".join(misses),
            png=str(png.relative_to(out)),
        )


if __name__ == "__main__":
    for path in sorted(base.glob("[0-9]*/*")):
        if not path.is_dir() or path.name not in boxes:
            continue
        if sys.argv[1:] and "/".join(path.parts[-2:]) not in sys.argv[1:]:
            continue
        rs = list(rate(path))
        if not rs:
            continue
        csvfile(path / "scores.csv", rs)
        for r in rs:
            print(
                r["scene"],
                r["w"],
                r["tag"],
                r["spp"],
                round(r["first"]),
                round(r["warm"] or 0),
                *(
                    round(r[k], 2)
                    for k in (
                        "psnr",
                        "edge",
                        "subject",
                        "receiver",
                        "low",
                        "subject_low",
                        "receiver_low",
                        "subject_p99",
                        "receiver_p99",
                        "subject_bias",
                        "receiver_bias",
                    )
                ),
                flush=True,
            )
