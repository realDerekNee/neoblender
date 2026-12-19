"""Double-precision Sutherland-Hodgman check on the triangles the GPU actually clipped."""

import json
from statistics import mean
import sys
from gate7 import here7 as here, save, table


def cut(points, k, wall, sign):
    out = []
    if points:
        a = points[-1]
        for b in points:
            left = sign * (a[k] - wall) >= 0
            right = sign * (b[k] - wall) >= 0
            if left != right:
                t = (wall - a[k]) / (b[k] - a[k])
                out.append([a[j] + t * (b[j] - a[j]) for j in (0, 1)])
            if right:
                out.append(b)
            a = b
    return out


def area(tri):
    poly = [tri[0:2], tri[2:4], tri[4:6]]
    for k in [0, 1]:
        poly = cut(cut(poly, k, 0, 1), k, 1, -1)
    return 0.5 * abs(sum(b[0] * a[1] - a[0] * b[1] for a, b in zip(poly, poly[1:] + poly[:1])))


def evaluate(tag, verify):
    result = []
    for row in map(json.loads, (here / (tag + ".jsonl")).read_text().splitlines()):
        if row["errors"]:
            continue
        (e,) = row["events"]
        assert len(e["clips"]) == len(e["bins"])
        for j, rec in enumerate(e["clips"]):
            cells = rec["cells"]
            exact = [area(x) for x in cells]
            gpu = [abs(x[6] - v) for x, v in zip(cells, exact)]
            grid = [abs(x[7] - v) for x, v in zip(cells, exact)]
            assert all(x[7] in [0.0, 1.0] for x in cells)
            result.append(
                dict(
                    frame=row["frame"],
                    time=e["start"] + j,
                    affected=rec["changed"],
                    sum_mass=rec["delta"] / 128,
                    witnesses=len(cells),
                    grid=sum(grid),
                    clip=sum(gpu),
                    worst=max(gpu, default=0.0),
                )
            )
    for i in sorted(set(x["frame"] for x in result)):
        r = [x for x in result if x["frame"] == i]
        n = sum(u["witnesses"] for u in r)
        print(
            i,
            "average quadrants",
            round(mean(u["affected"] for u in r)),
            "count",
            n,
            "mean error grid/clip",
            *(sum(u[k] for u in r) / max(1, n) for k in ["grid", "clip"]),
            "max",
            max(u["worst"] for u in r),
        )
    path = here / (tag + "-area.csv")
    if verify:
        assert [{k: str(v) for k, v in r.items()} for r in result] == table(path)
    else:
        save(path, result)


if __name__ == "__main__":
    evaluate(sys.argv[1], "--verify" in sys.argv)
