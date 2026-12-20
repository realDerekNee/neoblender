"""Development: entire independent GOPs, not a claimed delivery."""

from run14 import scene, ticket, keys, p, r, b, oldrun, N  # noqa: F401
from candidate14 import render
from time import perf_counter
from collections import Counter
import sys


def test(name, groups):
    exe = r / name
    seal = b.read(p / (name + "-build.json"))
    assert b.digest(exe) == seal["exe"]
    root = r / (name + "-tests")
    root.mkdir()
    report = dict(exe=seal["exe"], cases=[])
    with ticket("pilot-" + name) as (fd, m):
        report["lock"] = m
        start = perf_counter()
        for first in groups:
            for k in keys:
                folder = root / f"{k}-{first}"
                folder.mkdir()
                t = perf_counter()
                rows = []
                files = render(fd, folder, scene(k), first, exe, rows)
                group = b.encode(folder, first, files)
                files[0][0].unlink()
                a = rows[-1]
                hist = Counter()
                for c in a["counters"]:
                    if c["kind"] == "observed":
                        hist.update(c["hist"])
                case = dict(
                    k=k,
                    first=first,
                    wall=perf_counter() - t,
                    total=a["paths"],
                    trace=a["result"]["trace_ms"],
                    post=a["result"]["post_ms"],
                    history=a["result"]["history"],
                    hist=hist,
                    attempts=len(rows),
                    sha=group["sha"],
                )
                print(
                    k,
                    first,
                    round(case["wall"], 2),
                    round(a["paths"] / N / 20, 3),
                    {k: round(v / N / 20, 4) for k, v in hist.items()},
                    flush=True,
                )
                report["cases"].append(case)
                b.save(root / "progress.json", report)
                if perf_counter() - start > 185:
                    break
            if perf_counter() - start > 185:
                break
    b.save(p / (name + "-tests.json"), report)


if __name__ == "__main__":
    test(sys.argv[1], list(map(int, sys.argv[2:])) or [200, 100, 0, 220])
