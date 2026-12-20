"""Read back pre-OIDN, OIDN, and reconstructed output of the *same* render.
Use original AgX bytes and linear-light means. No regrading or fitted regions.
"""

from io import BytesIO
from pathlib import Path
import hashlib, json, sys, shutil
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from restore8 import decode
from intervals import save
from measure import roi, fields, body
from run12 import independent, root, folder, sha, ticket, launch, proof

win = dict(
    fields,
    lower=(872, 744, 384, 256),
    left=(714, 624, 256, 256),
    glint=(1032, 811, 96, 28),
    glass=(640, 320, 650, 700),
    right=(1060, 690, 148, 122),
)
screen = (0, 0, 1920, 1080)
rgb = np.array([0.2126, 0.7152, 0.0722])
imgs = folder / "images"
imgs.mkdir(exist_ok=True)


def read8(p):
    with Image.open(p) as im:
        assert im.size == (1920, 1080)
        return np.asarray(im.convert("RGB"))


def getref(frame):
    p = (
        Path("target/vol2/hero")
        / ("perfume" if frame == 36 else f"v5-perfume-{frame}")
        / "reference-2048.png"
    )
    q = p.with_name("mean.npy.v8z")
    if q.exists():
        x = np.load(BytesIO(decode(q.read_bytes())))
    else:
        x = np.load(p.with_name("mean.npy"))
    assert sha(p) == sha(folder.parent / "NeoBlender-Volume-R10/1080p/perfume/2048" / f"{frame}.png")
    return read8(p), x[::-1]


def rms(v):
    return np.sqrt(np.mean(np.square(v, dtype=np.float64)))


def glints(arr, key):
    y = roi(arr, screen, win["glint"]) @ rgb
    for k in [150, 165, 180, 195, 210, 225]:
        lit = y.max(0) >= k
        d = np.diff(np.r_[0, lit.astype(int), 0])
        first = np.flatnonzero(d == 1)
        end = np.flatnonzero(d == -1)
        yield dict(
            **key,
            threshold=k,
            lit=int(lit.sum()),
            runs=len(first),
            longest=int(max(end - first, default=0)),
            peak=y.max(),
            intervals=" ".join(f"{a+1032}-{b+1031}" for a, b in zip(first, end)),
        )


def measure(a, linear, b, ref, n, key):
    for name, rect in win.items():
        m = roi(n, screen, rect)
        r = roi(a, screen, rect).astype(float)
        t = roi(b, screen, rect).astype(float)
        linearA = (
            linear[name] if isinstance(linear, dict) else roi(linear, screen, rect).mean((0, 1), dtype=float)
        )
        linearB = roi(ref, screen, rect).mean((0, 1), dtype=float)
        err = r - t
        Y = r @ rgb
        T = t @ rgb
        D = Y - T
        hf = Y - gaussian_filter(Y, 1.0)
        goal = T - gaussian_filter(T, 1.0)
        # Remove the slow trend in the column-mean residual and measure the
        # remaining vertically coherent error; horizontal log is a control.
        stripe = lambda x: rms(x - gaussian_filter1d(x, 6.0))
        yield dict(
            **key,
            region=name,
            n_mean=m.mean(),
            n_min=m.min(),
            n_max=m.max(),
            linear_R=linearA[0],
            ref_R=linearB[0],
            dR=linearA[0] - linearB[0],
            dG=linearA[1] - linearB[1],
            dB=linearA[2] - linearB[2],
            rmse=rms(err),
            display_R=err[:, :, 0].mean(),
            hf=rms(hf),
            ref_hf=rms(goal),
            hf_error=rms(hf - goal),
            col=stripe(D.mean(0)),
            row=stripe(D.mean(1)),
        )


def reduce(d, frame, seed, mode):
    stem = d / "film"
    meta = dict(frame=frame, seed=seed, mode=mode)
    name = f"f{frame}-{seed}-{mode}"
    raw = np.memmap(stem.with_suffix(".aov"), "<f4", "r", offset=8, shape=(3, 1080, 1920, 3))[0]
    den = np.memmap(stem.with_suffix(".clean"), "<f4", "r", shape=raw.shape)
    final = np.memmap(stem.with_suffix(".final"), "<f4", "r", shape=raw.shape)
    n = np.memmap(stem.with_suffix(".samples"), "<u2", "r", shape=(1080, 1920))
    assert n.min() > 0 and n.max() <= 256
    if mode == "fixed":
        assert np.all(n == 256)
    b, ref = getref(frame)
    summary = []
    runs = []
    manifest = {}
    for stage, data, ext in [("raw", raw, "raw.png"), ("oidn", den, "oidn.png"), ("final", final, "png")]:
        k = dict(**meta, stage=stage)
        src = d / ("film." + ext)
        a = read8(src)
        assert np.isfinite(data).all()
        summary.extend(measure(a, data, b, ref, n, k))
        if frame == 16:
            runs.extend(glints(a, k))
        dst = imgs / (name + "-" + stage + ".png")
        assert not dst.exists()
        shutil.move(src, dst)
        manifest[stage] = dict(png=sha(dst), linear=hashlib.sha256(data.tobytes()).hexdigest())
    meta.update(samples=dict(zip(*[v.tolist() for v in np.unique(n, return_counts=True)])), images=manifest)
    archive = folder / "proof"
    save(archive / (name + ".csv"), summary)
    if runs:
        save(archive / (name + "-runs.csv"), runs)
    (archive / (name + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
    del raw, den, final, n, data
    for ext in ["samples", "aov", "clean", "final"]:
        stem.with_suffix("." + ext).unlink()


def batch(frame, seed, tag, build="ledger", modes=("fixed", "adaptive")):
    cfg = json.loads((proof / "settings.json").read_text())[str(frame)]["sampling"]
    assert cfg["samples"] == 256 and not cfg["use_adaptive_sampling"] and not cfg["use_denoising"]
    jobs = []
    with ticket(tag, 130) as run:
        if tag == "f16base":
            independent("fresh", runner=run)
        for k in modes:
            th = "off" if k == "fixed" else cfg["adaptive_threshold"]
            d = launch(
                run, tag + "-" + k, [[frame, "film", 256, seed]], gpu=True, build=build, NB_ADAPTIVE=th
            )
            jobs.append((d, frame, seed, k))
    for args in jobs:
        reduce(*args)


if __name__ == "__main__":
    for pair in sys.argv[1:]:
        i, s, tag = pair.split(",")
        batch(int(i), int(s), tag)
