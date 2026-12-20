"""Use the same scene loading, 20-frame encoding, and path validation for pilots and deliveries."""
from collections import Counter
from time import perf_counter
from pathlib import Path
import sys

from PIL import Image

from baseline import d, docs, work, ticket
import counts13

b = d.b


def render(fd, folder, scene, first, exe, rows, count=20):
    assert count == 20 and first % count == 0
    for attempt in range(3):
        name = folder / f"take-{attempt}.rgba"
        row, lines = d.oldrun(
            fd, [exe, scene, "1920", "1080", "64", "temporal", str(first), str(count), name],
            name.with_suffix(".log"),
        )
        ok = not row["code"] and row["result"]["frames"] == count and name.stat().st_size == count*b.N
        row.update(first=first, finished=count if ok else 0, source=name.name, counters=counts13.parse(lines))
        rows.append(row)
        if ok:
            a = row["result"]
            assert a["keys"] == a["motion"] == count
            assert a["observed"] and not a["repairs"] and a["guide"] > 0 and a["filter"] == "metal-nn"
            assert sum(x.startswith("r15 surface_history=") for x in lines)==1
            row["surface_history"] = any(x.startswith("r15 surface_history=true") for x in lines)
            assert row["surface_history"] == (a["detail"] > 64)
            row["verified"] = counts13.check(row["counters"], a)
            row["paths"] = row["verified"]["total"]
            assert row["verified"]["matched"]
            b.save(folder / "jobs.json", rows)
            return [(name, i) for i in range(count)]
        b.save(folder / "jobs.json", rows)
        if any("unavailable temporal path" in s or "program_source:" in s for s in lines):
            raise RuntimeError(lines[-5:])
        if name.exists():
            name.unlink()
    raise RuntimeError((first, rows[-1]["errors"]))


def pilot(name, cases):
    exe = work / name
    seal = b.read(docs / (name + "-build.json"))
    assert seal["exe"] == b.digest(exe)
    root = work / (name + "-tests")
    root.mkdir()
    result = dict(exe=seal["exe"], cases=[], locks=[])
    while len(result["cases"]) < len(cases):
        with ticket(f"pilot-{name}-{len(result['cases'])}") as (fd, receipt):
            result["locks"].append(receipt)
            started = perf_counter()
            costs = []
            for pair in cases[len(result["cases"]):]:
                key, n = pair.split("-")
                first = int(n)
                folder = root / pair
                folder.mkdir()
                t = perf_counter()
                rows = []
                src = render(fd, folder, d.scene(key), first, exe, rows)
                group = b.encode(folder, first, src)
                for i in (16, 60, 103, 201, 229):
                    if first <= i < first+20:
                        Image.frombytes("RGBA",(1920,1080),b.pixels(src[i-first])).save(
                            folder/f"{i:03}.png",compress_level=1)
                src[0][0].unlink()
                job = rows[-1]
                hist = Counter()
                for obs in job["counters"]:
                    if obs["kind"] == "observed":
                        hist.update(obs["hist"])
                cost = perf_counter() - t
                costs.append(cost)
                item = dict(key=key,first=first,wall=cost,hist=hist,
                            paths=job["paths"],spp=job["paths"]/(d.N*20),
                            static=job["surface_history"],sha=group["sha"],attempts=len(rows))
                result["cases"].append(item)
                b.save(folder / "receipt.json", dict(jobs=rows, group=group))
                print(item, flush=True)
                if perf_counter()-started+max(max(costs)*1.25,95)>212:
                    break
        b.save(root / "progress.json", result)
    b.save(docs / (name+"-tests.json"), result)


if __name__ == "__main__":
    pilot(sys.argv[1], sys.argv[2:])
