"""Audit peak locations (AgX pixels, zero-based, top left) and symmetric repeatability."""

from gate9 import *
from scipy.spatial.distance import cdist


def reference(i):
    box = glass["perfume", i]
    d = root / "hero" / key("perfume", i)
    a, b, full = [peaks(d / p, box) for p in ("reference-1024.png", "holdout.png", "reference-2048.png")]
    m = pair(a, b, 1)
    return box, full, (a[m[:, 0]] + b[m[:, 1]]) * 0.5


def match(i, tag, p, left=0, top=0):
    (x, y, w, h), ref, rep = reference(i)
    spot = peaks(p, (x - left, y - top, w, h))
    mi = pair(ref, spot, 1)
    reliable = pair(rep, spot, 1)
    found = dict(mi)
    stable = dict(pair(ref, rep, 1))
    d = cdist(ref, spot) if len(spot) else np.full((len(ref), 1), np.inf)
    fields = dict(
        frame=i,
        variant=tag,
        count=len(spot),
        ref=len(ref),
        hit=len(mi),
        exact=int(sum((ref[k] == spot[j]).all() for k, j in mi)),
        shared=len(rep),
        shared_hit=len(reliable),
        near2=len(pair(ref, spot, 2)),
        near3=len(pair(ref, spot, 3)),
        f1=2 * len(mi) / (len(spot) + len(ref)),
    )
    locations = []
    for k, (ry, rx) in enumerate(ref):
        delta = spot[found[k]] - ref[k] if k in found else ("", "")
        locations.append(
            dict(
                frame=i,
                variant=tag,
                ref_x=x + rx,
                ref_y=y + ry,
                repeatable=k in stable,
                matched=k in found,
                dx=delta[1],
                dy=delta[0],
                nearest=round(d[k].min(), 4),
            )
        )
    return fields, locations


def inspect(out, native_tag, cy_tag):
    out.mkdir(exist_ok=True, parents=True)
    rows, points, controls = [], [], []
    for i in sites:
        for tag, p in [
            ("R8", base8 / "pilot" / "take" / "perfume" / f"{i-1:03d}.png"),
            ("OIDN96", base / "cy-96-100" / str(i) / "oidn.png"),
            (native_tag, base / native_tag / "study" / "perfume" / f"{i-1:03d}.png"),
            (cy_tag, base / cy_tag / str(i) / "mix.png"),
        ]:
            if p.is_file():
                row, loc = match(i, tag, p)
                rows.append(row)
                points.extend(loc)
        for p in sorted((base8 / "glint-crops").glob(f"{i}-*.png")):
            with Image.open(p) as im:
                assert im.size == (256, 384)
            controls.append(match(i, "OIDN-" + p.stem.split("-", 1)[1], p, 864, 288)[0])
        for p in sorted((base / "replay").glob(f"*/{i}/mix.png")):
            controls.append(match(i, "preview-" + p.parents[1].name, p)[0])
    table(out / "matches.csv", rows)
    table(out / "positions.csv", points)
    table(out / "regions.csv", controls)
    for group in (rows, controls):
        for t in dict.fromkeys(r["variant"] for r in group):
            data = [r for r in group if r["variant"] == t]
            totals = [
                sum(r[k] for r in data) for k in ("count", "hit", "exact", "shared_hit", "near2", "near3")
            ]
            print(t, len(data), *totals, round(2 * totals[1] / (totals[0] + sum(r["ref"] for r in data)), 4))


if __name__ == "__main__":
    inspect(Path(sys.argv[1]), *sys.argv[2:])
