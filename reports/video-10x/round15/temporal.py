"""Locate temporal residuals using the independent frame pairs, separate from the gate."""

from hashlib import sha256
import sys
import numpy as np
from offline15 import q, docs, references, unpack, g, boxes, keys


def measure(k, verify):
    refs = references(k, True)
    source = {}
    for key in (k + "-64", k):
        source[key] = {int(x["frame"]): x for x in q.table(docs / (key + "-observed.csv"))}
    rows = []
    for first in g.ids[::2]:
        pair = first, first + 1
        y = [g.assess6.luma(refs[i].astype("f")) for i in pair]
        gradients = [np.hypot(*np.gradient(v)) for v in y]
        edge = np.maximum(*gradients) > 12
        errors = []
        for tag in (k + "-64", k):
            residual = []
            for i, target in zip(pair, y):
                im = unpack(docs / (tag + ".mp4"), i)
                assert sha256(im.tobytes()).hexdigest() == source[tag][i]["decoded_sha"]
                residual.append(g.assess6.luma(im.astype("f")) - target)
            change = abs(residual[1] - residual[0])
            assert abs(g.avg(change) - float(source[tag][first + 1]["tmae"])) < 1.0e-6
            errors.append(change)

        def add(region, area):
            a, b = [v[area] for v in errors]
            rows.append(
                dict(
                    first=first,
                    second=first + 1,
                    cohort=g.labels[first],
                    boundary=(first + 1) % 20 == 0,
                    region=region,
                    pixels=a.size,
                    base=g.avg(a),
                    new=g.avg(b),
                    ratio=g.avg(b) / g.avg(a),
                    contribution=(g.avg(b) - g.avg(a)) * a.size / (1920 * 1080),
                )
            )

        add("full", np.s_[:, :])
        add("edge", edge)
        add("other", ~edge)
        for i in pair:
            for name, (x0, y0, x1, y1) in boxes.get((k, i), {}).items():
                add(name, np.s_[y0:y1, x0:x1])
    g.store(k + "-paired.csv", rows, verify)
    for region in dict.fromkeys(x["region"] for x in rows):
        values = [x for x in rows if x["region"] == region]
        print(
            k,
            region,
            len(values),
            {
                f: round(float(np.mean([x[f] for x in values])), 7)
                for f in ("pixels", "base", "new", "contribution")
            },
        )


if __name__ == "__main__":
    for k in [v for v in sys.argv[1:] if v in keys] or keys:
        measure(k, "--verify" in sys.argv)
