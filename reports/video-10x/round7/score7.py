"""Measure native pixels and time using the same successful-path cost model as round 6."""

import sys
from hashlib import sha256
from statistics import mean
from io import BytesIO
from zipfile import ZipFile

from PIL import Image
import numpy as np

from gate7 import here7 as here, compare, save, table
import assess6

assess6.here = here
assess6.tmp = here.parents[2] / ".experiment/r7"


pixels = 1920 * 1080


def costs(tag, scene, i):
    r, runs = assess6.trial(tag, scene, i)
    (e,) = r["events"]
    (o,) = e["outputs"]
    paths = e["path_seconds"]
    vis = e["visibility_seconds"]
    assert r["code"] == 0 and r["output"]["frames"] == 1
    assert e["radius"] == r["radius"] and e["start"] == i - r["radius"] and o["frame"] == i
    assert len(paths) == len(vis) == 2 * r["radius"] + 1 and not e["motion"]
    assert all(0 <= a < b for a, b in zip(vis, paths))
    bins = e.get("bins")
    if bins:
        assert len(bins) == len(vis)
        assert sum(e["secondary_bytes"]) + e["primary_bytes"] == e["packet_bytes"]
        for j, (na, nb, nc, _) in enumerate(bins):
            reserved = e["secondary_bytes"][(e["start"] + j) % len(bins)]
            mixed = na + nb + nc - 4 * pixels
            # One extra packet per mixed quadrant, and one more for each third group.
            third = e["thirds"][j] if "thirds" in e else 0
            assert 0 <= third <= mixed - third <= 4 * pixels
            assert 16 * pixels + 40 * mixed <= reserved < 16 * pixels + 40 * mixed + (1 << 20)
        for row in bins:
            a, b, c, n = row
            mixed = a + b + c - 4 * pixels
            if tag == "slim21":
                # First build copied the allocation counter into the path
                # accumulator. Verify the exact extra term before correcting.
                assert n == mixed + a + 2 * b + 4 * c
                n -= mixed
                row[3] = n
            assert 4 * pixels <= a + b + c <= (12 if r["variant"] in ("multi", "response") else 8) * pixels
            # Each classified quadrant contributes its main layer once
            # and may contribute one or two other groups. n counts full paths.
            scales = {"dense": (4, 8), "lean": (2, 3), "sparse3": (2, 3), "cap2": (2, 2)}.get(
                r["variant"], (2, 4)
            )
            assert n == (r["spp"] // 4) * (a + scales[0] * b + scales[1] * c)
        spp = mean(b[-1] / pixels for b in bins)
        split = mean(sum(b[:3]) / (4 * pixels) - 1 for b in bins)
    else:
        spp = r["spp"]
        split = None
    return dict(
        cold=sum(a["wall"] for a in runs),
        failed=sum(a["wall"] for a in runs if a["errors"]),
        spp=spp,
        split=split,
        geometry=mean(vis),
        path=mean(paths),
        min_path=min(paths),
        max_path=max(paths),
        resolve=o["resolve"],
        post=o["total"] - o["resolve"],
        fixed=r["wall"] - sum(paths) - o["total"],
        ring=e["packet_bytes"],
    )


def evaluate(items, output, archives=None):
    rows = []
    summary = []

    def sensor(tag, scene, i):
        r, _ = assess6.trial(tag, scene, i)
        path = assess6.tmp / tag / r["name"]
        if archives:
            raw = (
                Image.open(BytesIO(archives.read(tag + "/" + path.stem + ".png"))).convert("RGBA").tobytes()
            )
        else:
            raw = path.with_suffix(".rgba").read_bytes()
        assert sha256(raw).hexdigest() == r["rgba"]
        return np.frombuffer(raw, "u1").reshape(1080, 1920, 4)[:, :, :3]

    for tag, scene in items:
        group, avg = compare(scene, tag, sensor, costs)
        rows.extend(group)
        summary.append(avg)
        print(
            "packet bytes",
            int(avg["ring"]),
            "path",
            round(avg["path"], 4),
            "resolve",
            round(avg["resolve"], 4),
        )
    for file, rs in [(output + ".csv", summary), (output + "-frames.csv", rows)]:
        if archives:
            stored = table(here / file)
            assert len(stored) == len(rs)
            for row, r in zip(stored, rs):
                for k, v in r.items():
                    if isinstance(v, (float, np.floating)):
                        assert abs(float(row[k]) - v) < 1.0e-6, (k, v, row[k])
                    else:
                        assert row[k] == str(v)
        else:
            save(here / file, rs)


if __name__ == "__main__":
    if sys.argv[1] == "--verify":
        with ZipFile(here / "native.zip") as z:
            items = [(r["tag"], r["scene"]) for r in table(here / "experiments.csv")]
            evaluate(items, "experiments", z)
    elif sys.argv[1] == "--pack":
        with ZipFile(here / "native.zip", "w") as dst:
            for arow in table(here / "experiments.csv"):
                tag, scene = arow["tag"], arow["scene"]
                for i in assess6.cases[scene]:
                    r, _ = assess6.trial(tag, scene, i)
                    src = assess6.tmp / tag / r["name"]
                    im = Image.frombytes("RGBA", (1920, 1080), src.with_suffix(".rgba").read_bytes())
                    assert im.getchannel("A").getextrema() == (255, 255)
                    out = BytesIO()
                    im.convert("RGB").save(out, "PNG")
                    dst.writestr(tag + "/" + src.stem + ".png", out.getvalue())
    else:
        evaluate([t.split(",") for t in sys.argv[2:]], sys.argv[1])
