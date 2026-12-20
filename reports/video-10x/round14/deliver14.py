"""Overlap one CPU group encode with the next GPU render. No work survives its ticket."""

import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from PIL import Image
from run14 import b, p, r, scene, ticket, oldrun, run12  # noqa: F401
from candidate14 import render


def encode(sub, first, src):
    start = perf_counter()
    group = b.encode(sub, first, src)
    for i in (16, 60, 103, 201, 229):
        if first <= i < first + 20:
            Image.frombytes("RGBA", (1920, 1080), b.pixels(src[i - first])).save(
                sub.parent / f"{i:03}.png", compress_level=1
            )
    group["encoder_cpu_wall"] = perf_counter() - start
    return group


def film(k):
    d = scene(k)
    exe = r / "candidate"
    seal = b.read(p / "candidate-build.json")
    assert seal["exe"] == b.digest(exe)
    freeze = b.read(p / "frozen.json")
    assert freeze["exe"] == seal["exe"]
    assert all(b.digest(p / file) == h for file, h in freeze["code"].items())
    out = r / k
    out.mkdir()
    record = dict(tag=k, scene=k, exe=seal["exe"], groups=[], jobs=[], locks=[], overlap=True)
    groups = record["groups"]

    def collect(job):
        sub, rows, src, future = job
        result = future.result()
        assert result["frames"][0]["frame"] == len(groups) * 20
        record["jobs"].extend(rows)
        groups.append(result)
        b.save(sub / "receipt.json", dict(jobs=rows, group=result))
        yield from src
        for path in {f for f, _ in src}:
            path.unlink()

    def emit():
        while len(groups) < 12:
            with ticket(f"{k}-F{len(groups) * 20:03}") as (fd, m), ThreadPoolExecutor(max_workers=1) as cpu:
                timer = perf_counter()
                record["locks"].append(m)
                times = []
                pending = None
                for first in range(len(groups) * 20, 240, 20):
                    sub = out / f"{first:03}"
                    sub.mkdir()
                    one = perf_counter()
                    rows = []
                    src = render(fd, sub, d, first, exe, rows)
                    future = cpu.submit(encode, sub, first, src)
                    if pending is not None:
                        yield from collect(pending)
                    pending = (sub, rows, src, future)
                    times.append(perf_counter() - one)
                    print(k, first, round(times[-1], 2), round(perf_counter() - timer, 1), flush=True)
                    if perf_counter() - timer + max(times) * 1.2 > 210:
                        break
                yield from collect(pending)
            b.save(out / "progress.json", record)

    checks = run12.inspect_sources(emit())
    final = perf_counter()
    digest, repeats = b.join(out, p / (k + ".mp4"))
    finish = perf_counter() - final
    record.update(
        checks=checks,
        repeats=repeats,
        sha=digest,
        finish=finish,
        wall=sum(x["wall"] for x in record["locks"]) + finish,
    )
    b.save(p / (k + ".json"), record)
    print(k, "finished", record["wall"], checks["veto"], repeats, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        film(name)
