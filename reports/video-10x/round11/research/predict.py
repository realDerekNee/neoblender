"""Select blocks using only R11 proposals and four older raw witness triples."""

from bounds import g, here, keys, p, tiles
from hashlib import sha256
from zipfile import ZipFile
from PIL import Image
from scipy.ndimage import uniform_filter, laplace
import numpy as np
import json
import sys

training = ("washer", "flacon", "ship", "carom")
shape = (270, 480)


def pool(x):
    return (tiles(x, 4) / 16).reshape(shape)


def features(c):
    y = g.assess6.luma(c.astype("f")).astype("d")
    m = pool(y)
    chroma = pool(np.ptp(c, axis=2))
    v = np.maximum(0, pool(y * y) - m * m)
    dy, dx = np.gradient(y)
    mag = pool(np.hypot(dx, dy))
    lap = pool(abs(laplace(y)))
    near = [abs(t - uniform_filter(t, size=3)) for t in (m, chroma, v, mag, lap)]
    return np.column_stack([m.ravel()] + [np.log1p(t).ravel() for t in (chroma, v, mag, lap, *near)])


def expand(x, mu, sigma):
    t = np.clip((x - mu) / sigma, -5, 5)
    i, j = np.triu_indices(t.shape[1])
    return np.column_stack([t, (t[:, i] * t[:, j])])


def fit():
    data = json.loads((here / "probes.json").read_text())
    xs, ys = [], []
    for k in training:
        rec = data["cases"][k]
        with ZipFile(here / (k + "-probes.zip")) as z:

            def load(key, expected):
                raw = z.read(key)
                assert sha256(raw).hexdigest() == expected
                if key.endswith(".png"):
                    with z.open(key) as stream:
                        return np.array(Image.open(stream).convert("RGB"))
                return np.frombuffer(raw, "u1").reshape(1080, 1920, 4)[:, :, :3]

            a = load("native.rgba", rec["witness"]["stock_sha"])
            c = load("standard.rgba", rec["variants"]["standard"]["hash"])
            t = load("judge.png", rec["witness"]["independent_sha"])
        xs.append(features(c))

        def loss(img):
            sq = ((img.astype("i4") - t) ** 2).sum(2)
            err = abs(g.assess6.luma(img.astype("f")) - g.assess6.luma(t.astype("f")))
            return np.column_stack((pool(sq).ravel(), pool(err).ravel()))

        native = loss(a)
        ys.append(np.clip((loss(c) - native) / native.mean(axis=0), -10, 10))
    x = np.vstack(xs)
    y = np.vstack(ys)
    mu, sigma = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-9)
    X = expand(x, mu, sigma)
    mx, my = X.mean(axis=0), y.mean(axis=0)
    X -= mx
    y -= my
    w = np.linalg.solve(X.T @ X + len(X) * 0.01 * np.eye(X.shape[1]), X.T @ y)
    return dict(mu=mu, sigma=sigma, w=w, offset=my - mx @ w)


def infer(k, model):
    gate = np.zeros((1080, 1920))
    gate[g.box] = 1
    center = 4 * pool(gate).ravel()
    pred = {}
    old = None
    for i, img in enumerate(g.frames(p / f"{k}-proposal.mp4")):
        if i not in g.labels:
            continue
        x = expand(features(img), model["mu"], model["sigma"])
        out = x @ model["w"] + model["offset"]
        score = out[:, 0] + out[:, 1] * (1 + center)
        if i - 1 not in g.pairs[g.labels[i]]:
            old = i, score
            continue
        assert old[0] + 1 == i
        score += old[1]
        indices = np.argsort(-score, kind="stable")[: len(score) // 20]
        mask = np.zeros_like(score, dtype=bool)
        mask[indices] = score[indices] > 0
        pred[str(i)] = np.packbits(mask)
    assert len(pred) == 10
    dst = here / (k + "-masks.npz")
    np.savez_compressed(dst, **pred)
    print(k, sha256(dst.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    model = fit()
    np.savez(here / "ridge.npz", **model)
    for k in sys.argv[1:] or keys:
        infer(k, model)
