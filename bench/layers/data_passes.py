"""Compare the original file's enabled data passes without averaging IDs or Z."""
import argparse
from pathlib import Path

import numpy as np

from compare import matte_scores
from film import read_exr
from quality import csv_file, mean


def geometry(actual, ref):
    for key, expected in sorted(ref.items()):
        if not key.endswith((".Normal", ".Depth")):
            continue
        received = actual[key]
        if received.shape != expected.shape or not np.isfinite([received, expected]).all():
            raise ValueError("inconsistent or nonfinite pass: " + key)
        normal = key.endswith(".Normal")
        if normal:
            na, nb = (np.linalg.norm(v, axis=-1) for v in (received, expected))
            a, b = na > 1.e-6, nb > 1.e-6
        else:
            a, b = (v[..., 0] < 1.e9 for v in (received, expected))
        both = a & b
        row = dict(channel=key, missing=mean(~a & b), extra=mean(a & ~b), overlap=mean(both),
                   mismatch=mean(a ^ b))
        if normal:
            row["component_mae"] = mean(abs(received - expected))
        if both.any():
            x, y = received[both].astype(np.float64), expected[both].astype(np.float64)
            if normal:
                def unit(z):
                    return z / np.linalg.norm(z, axis=-1, keepdims=True)
                u, v = unit(x), unit(y)
                angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), (u*v).sum(-1)))
                row.update(angle_degrees=mean(angles), angle_p95=np.percentile(angles, 95))
            else:
                dz = abs(x-y)
                row.update(z_mae=mean(dz), z_p95=np.percentile(dz, 95))
        yield row
    for k in ref:
        if ".Crypto" in k and (k not in actual or actual[k].shape != ref[k].shape):
            raise ValueError("missing or malformed matte: " + k)
    for scores in matte_scores(actual, ref):
        yield dict(channel=scores["pass_name"], matte_l1=scores["mae"])


def data(folder, native):
    return {k: v for k, v in read_exr(folder/("neo.exr" if native else "cycles.exr")).items()
            if ".Crypto" in k or k.endswith((".Depth", ".Normal"))}


def measures(a):
    high = [data(path, False) for path in a.high]
    for engine, paths, native in (("R2", a.previous, True), ("Neo", a.neo, True), ("Cycles", a.low, False)):
        for path in paths:
            film = data(path, native)
            for ref, d in zip(high, a.high, strict=True):
                for row in geometry(film, ref):
                    yield dict(engine=engine, trial=path.name, reference=d.name, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    for arg in ("high", "previous", "neo", "low"):
        parser.add_argument("--"+arg, type=Path, nargs=2, required=True)
    args = parser.parse_args()
    csv_file(args.out, measures(args))
