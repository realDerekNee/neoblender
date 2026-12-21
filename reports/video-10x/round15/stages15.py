"""Post hoc source-versus-encoded diagnostics. Never select settings from these crops."""

from hashlib import sha256
from math import log10
import sys

import numpy as np
from offline15 import docs, g, keys, references, read, unpack
import stages14


def analyze(k, verify):
    assert stages14.p == docs
    stages14.analyze(k, verify)
    frames = stages14.archive(k, True)
    points = [v for v in read(k + "-review")["stills"] if v["frame"] in stages14.samples]
    if not points:
        return []
    truth = references(k, True)
    crops = g.table(docs / (k + "-crop-check.csv"))
    rows = []
    for sample in points:
        i = sample["frame"]
        x0, y0, x1, y1 = sample["crop"]
        box = np.s_[y0:y1, x0:x1]
        ref = truth[i].astype("f")[box]
        (known,) = [r for r in crops if r["reason"] == sample["reason"] and int(r["frame"]) == i]
        for name, tag in (("base", k + "-64"), ("new", k)):
            movie = unpack(docs / (tag + ".mp4"), i)
            (row,) = [r for r in g.table(docs / (tag + "-observed.csv")) if int(r["frame"]) == i]
            assert sha256(movie.tobytes()).hexdigest() == row["decoded_sha"]
            for version, image in (("input", frames[i, name]), ("decoded", movie)):
                src = image.astype("f")[box]
                error = g.assess6.luma(src) - g.assess6.luma(ref)
                mse = float(np.square(src - ref).mean(dtype="f8"))
                mae = g.avg(abs(error))
                if version == "decoded":
                    assert abs(mae - float(known[name + "_mae"])) < 1e-6
                rows.append(dict(scene=k, frame=i, region=sample["reason"], arm=name, version=version,
                                 x=x0, y=y0, width=x1 - x0, height=y1 - y0, mae=mae, bias=g.avg(error),
                                 psnr=10 * log10(255**2 / mse) if mse else ""))
    return rows


if __name__ == "__main__":
    verify = "--verify" in sys.argv
    data = []
    for name in keys:
        data.extend(analyze(name, verify))
    g.store("crop-stages.csv", data, verify)
    print("checked", len(data), "rows from pre-existing inputs")
