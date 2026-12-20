"""Development comparisons on the same frames, no 64-spp data required."""

from compare_dev import g, q, ground, unpack, keys, r, p, read
from statistics import mean
import sys


def paired(name, k):
    tests = read(name + "-tests")
    chosen = {x["first"]: x for x in tests["cases"] if x["k"] == k}
    results = []
    for i in (16, 103, 201, 229):
        first = i // 20 * 20
        if first not in chosen:
            continue
        job = chosen[first]
        file = r / (name + "-tests") / f"{k}-{first}" / "group.mp4"
        assert q.sha(file) == job["sha"]
        if not all((r / (k + "-ref256") / f"{j:03}.png").is_file() for j in (i, i + 1)):
            continue
        prev = None
        for j in (i, i + 1):
            _, tgt = ground(k, j)
            image = unpack(file, j - first)
            err = g.assess6.luma(image.astype("f")) - g.assess6.luma(tgt.astype("f"))
            numbers = g.assess6.metrics(image, tgt, k)[0]
            results.append(
                dict(
                    name=name,
                    scene=k,
                    frame=j,
                    seconds=job["wall"],
                    spp=job["total"] / (1920 * 1080 * 20),
                    psnr=numbers["psnr"],
                    ssim=numbers["ssim"],
                    mae=numbers["mae"],
                    roi=g.avg(abs(err[g.box])),
                    time=g.avg(abs(err - prev)) if j > i else "",
                )
            )
            prev = err
    if results:
        print(
            name,
            k,
            len(results),
            {
                field: round(
                    float(
                        mean(
                            row[field]
                            for row in results
                            if row[field] != "" and (field != "roi" or row["frame"] in (16, 103, 229))
                        )
                    ),
                    5,
                )
                for field in ("spp", "seconds", "psnr", "ssim", "roi", "time")
            },
            flush=True,
        )
    return results


if __name__ == "__main__":
    results = []
    for k in [k for k in keys if k in sys.argv] or keys:
        for name in ("pilotA", "pilotB"):
            if (p / (name + "-tests.json")).is_file():
                results.extend(paired(name, k))
    if "--save" in sys.argv:
        assert len(results) == 48
        g.save(p / "matched.csv", results)
