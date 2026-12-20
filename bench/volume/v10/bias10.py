"""Spatially constant and varying components of squared error. No image corrections."""

from metric10 import *
import math


def measure(image, ref):
    delta = at(image, 720, 690, 244, 124).astype(float) - at(ref, 720, 690, 244, 124)
    bias = delta.mean((0, 1))
    spatial = rmse(delta - bias)
    error = rmse(delta)
    assert math.isclose(spatial**2 + np.mean(bias * bias), error**2)
    return dict(R=bias[0], G=bias[1], B=bias[2], dc=rmse(bias), spatial=spatial, rmse=error)


def analyze(folder):
    results = []
    for r in read(folder / "proof/matched.csv"):
        n, i = key(r)
        if n != "perfume":
            continue
        d = folder / "1080p" / n

        def grab(label, k):
            return load(d / label / f"{i:02d}.png", r[k])

        t = grab("2048", "ref")
        a = measure(grab("Neo", "sha256"), t)
        b = measure(grab("Cycles", "cycles"), t)
        for value, field in [(a, "body"), (b, "cy_body")]:
            assert math.isclose(value["rmse"], float(r[field]))
        results.append(dict(frame=i, **a, **{"cy_" + k: v for k, v in b.items()}))
    assert len(results) == 13
    dump(folder / "proof/body-components.csv", results)
    for label in ["dc", "spatial", "rmse"]:
        m = np.array([[r[label] ** 2, r["cy_" + label] ** 2] for r in results])
        print(
            label,
            "mean squared energy",
            m.mean(0),
            "excess",
            np.mean(m[:, 0] - m[:, 1]),
            "pass",
            np.sum(m[:, 0] <= m[:, 1]),
        )
    print("red range", min(r["R"] for r in results), max(r["R"] for r in results))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
