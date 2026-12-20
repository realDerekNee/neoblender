"""Group by independent seed, with uncertainty for the small linear window."""

from metric10 import base, dump, read
import numpy as np


def report(rows):
    def matrix(kind, spp, part):
        mask = [r for r in rows if (r["build"], int(r["spp"]), r["branch"]) == (kind, spp, part)]
        assert len(mask) == len(set(r["seed"] for r in mask)) == (6 if kind == "cycles" else 12)
        return np.array([[float(r[channel]) for channel in "RGB"] for r in mask])

    def mean_and_variance(a):
        return a.mean(0), a.var(0, ddof=1) / len(a)

    result = []
    for spp in (80, 512):
        groups = []
        for label in ["volume+diffuse", "glossy", "transmission", "all"]:
            c, var_c = mean_and_variance(matrix("cycles", 2048, label))
            n, var_n = mean_and_variance(matrix("line", spp, label))
            groups.append(n - c)
            for idx, channel in enumerate("RGB"):
                result.append(
                    dict(
                        spp=spp,
                        part=label,
                        channel=channel,
                        cycles=c[idx],
                        neo=n[idx],
                        delta=n[idx] - c[idx],
                        se=np.sqrt((var_c + var_n)[idx]),
                        cycles_se=np.sqrt(var_c[idx]),
                        neo_se=np.sqrt(var_n[idx]),
                    )
                )
            print(spp, label, round(n[0] - c[0], 7), round(np.sqrt((var_c + var_n)[0]), 7))
        assert np.allclose(sum(groups[:-1]), groups[-1], atol=1.0e-10)
    return result


if __name__ == "__main__":
    d = base / "split"
    dump(d / "path-means.csv", report(read(d / "paths.csv")))
