"""Where did the center MAE change? Sum additive terms, using the same masks on both arms."""

import sys
import json
from zipfile import ZipFile
from scipy.ndimage import maximum_filter, minimum_filter
from compare_dev import unpack
from score14 import g, p, q, r, read, keys, references
from stages14 import rgb


def sources(k, tag, i):
    if (p / (k + "-inputs.zip")).is_file():
        group = read(tag)["groups"][i // 20]
        with ZipFile(p / (k + "-inputs.zip")) as blob:
            data = blob.read(f"{tag}/{i:03}.png")
        decoded = unpack(p / (tag + ".mp4"), i)
    else:
        d = r / tag
        sub = d / f"{i // 20 * 20:03}"
        group = json.loads((sub / "receipt.json").read_text())["group"]
        assert group["sha"] == q.sha(sub / "group.mp4")
        data = (d / f"{i:03}.png").read_bytes()
        decoded = unpack(sub / "group.mp4", i % 20)
    frame = group["frames"][i % 20]
    assert frame["frame"] == i
    return rgb(data, frame["sha"]), decoded


def study(k, ids, output, verify):
    truth = references(k, True)
    rows = []
    for i in ids:
        y = g.assess6.luma(truth[i].astype("f"))
        span = maximum_filter(y, 3) - minimum_filter(y, 3)
        for arm, tag in (("base", k + "-64"), ("new", k)):
            for stage, pix in zip(("input", "decoded"), sources(k, tag, i), strict=True):
                error = abs(g.assess6.luma(pix.astype("f")) - y)
                center = g.avg(error[g.box])
                values = {}
                for label, mask in (
                    ("low", span <= 2),
                    ("medium", (span > 2) & (span <= 12)),
                    ("high", span > 12),
                ):
                    values[label + "_n"] = int(mask[g.box].sum())
                    values[label] = g.avg((mask * error)[g.box])
                assert abs(center - sum(values[label] for label in ("low", "medium", "high"))) < 1.0e-6
                rows.append(dict(frame=i, arm=arm, stage=stage, center=center, **values))
    g.store(output, rows, verify)
    for stage in ("input", "decoded"):
        pairs = [[x for x in rows if x["arm"] == arm and x["stage"] == stage] for arm in ("base", "new")]
        diffs = {
            label: sum(b[label] - a[label] for a, b in zip(*pairs, strict=True)) / len(ids)
            for label in ("center", "low", "medium", "high")
        }
        print(k, stage, diffs)
        if stage == "decoded" and len(ids) == 3:
            a, b = [float(x["roi"]) for x in q.table(p / (k + "-quality.csv")) if x["group"] == "gate"]
            assert abs(b - a - diffs["center"]) < 1.0e-6


if __name__ == "__main__":
    verify = "--verify" in sys.argv
    if "--preview" in sys.argv:
        study("attic", (16,), "preview/F016-center.csv", verify)
    else:
        for name in [k for k in keys if k in sys.argv] or keys:
            study(name, (16, 103, 229), name + "-center.csv", verify)
