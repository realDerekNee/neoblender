"""Frozen R6 baseline, independent pairs and complete candidate deliveries."""

from pathlib import Path
from contextlib import contextmanager
from time import perf_counter
import signal
import sys

p = Path(__file__).resolve().parent
u = p.parent / "round13"
t = p.parent / "round12"
r = p.parents[2] / ".experiment/r14"
v = r.parent / "r12"
sys.path.insert(0, str(u))
from job13 import b, common, alarm, run12  # noqa:E402

common.r = b.r = r
common.p = p
b.stock = r / "base"
oldrun = b.run
keys = ("attic", "cone", "cloister")
pairs = (16, 30, 59, 76, 103, 134, 146, 187, 201, 229)
N = 1920 * 1080


def scene(k):
    assert k in keys
    d = v / k
    assert all(b.digest(d / name) == h for name, h in b.read(t / "inputs.json")[k]["inputs"].items())
    return d


@contextmanager
def ticket(task):
    with common.master("R14-" + task) as (fd, lock):
        old = signal.signal(signal.SIGALRM, alarm)
        lock["deadline_s"] = 240
        signal.setitimer(signal.ITIMER_REAL, 240)
        try:
            yield fd, lock
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)


def metered(fd, cmd, log, **env):
    result, lines = oldrun(fd, cmd, log, NB_ANIM_LOG_COUNTS="1", **env)
    counts = [list(map(int, x.split()[1:])) for x in lines if x.startswith("verified_shutter ")]
    done = [x for x in lines if x.startswith("frame ") and " at " in x]
    assert counts[: len(done)] == [[N, int(cmd[4])]] * len(done), (str(log), counts[:2], len(done))
    result["verified"] = counts
    result["retries"] = [x[:350] for x in lines if "retrying Metal shutter" in x]
    return result, lines


b.run = metered


def reference(k):
    d = scene(k)
    key = k + "-ref256"
    base = r / key
    base.mkdir(exist_ok=True)
    info = dict(exe=b.digest(b.stock), jobs=[], locks=[], hashes={})
    assert info["exe"] == b.read(p / "base-build.json")["exe"]
    while len(info["hashes"]) < 20:
        with ticket(key + "-" + str(len(info["hashes"]))) as (fd, m):
            info["locks"].append(m)
            timer = perf_counter()
            times = []
            for start in pairs[len(info["hashes"]) // 2 :]:
                dest = base / str(start)
                dest.mkdir()
                one = perf_counter()
                for path in b.exact(fd, d, dest, start, 2, info["jobs"], "ref", True):
                    target = base / path.name
                    info["hashes"][path.name] = b.digest(path)
                    path.rename(target)
                times.append(perf_counter() - one)
                print(key, start, round(times[-1], 3), flush=True)
                if perf_counter() - timer + max(times) * 1.2 > 218:
                    break
        b.save(base / "progress.json", info)
    b.save(p / (key + ".json"), info)


def film(k, candidate=False):
    d = scene(k)
    tag = k if candidate else k + "-64"
    exe = r / "candidate" if candidate else b.stock
    seal = b.read(p / ("candidate-build.json" if candidate else "base-build.json"))
    assert seal["exe"] == b.digest(exe)
    out = r / tag
    out.mkdir()
    record = dict(tag=tag, scene=k, exe=seal["exe"], groups=[], jobs=[], locks=[])
    groups = record["groups"]

    def emit():
        while len(groups) < 12:
            with ticket(f"{tag}-F{len(groups) * 20:03}") as (fd, m):
                timer = perf_counter()
                record["locks"].append(m)
                times = []
                while len(groups) < 12:
                    first = 20 * len(groups)
                    sub = out / f"{first:03}"
                    sub.mkdir()
                    one = perf_counter()
                    rows = []
                    if candidate:
                        from candidate14 import render

                        src = render(fd, sub, d, first, exe, rows)
                    else:
                        src = b.exact(fd, d, sub, first, 20, rows)
                    record["jobs"].extend(rows)
                    group = b.encode(sub, first, src)
                    groups.append(group)
                    b.save(sub / "receipt.json", dict(jobs=rows, group=group))
                    for i in [16, 60, 103, 201, 229]:
                        if first <= i < first + 20:
                            from PIL import Image

                            Image.frombytes("RGBA", (1920, 1080), b.pixels(src[i - first])).save(
                                out / f"{i:03}.png", compress_level=1
                            )
                    yield from src
                    for f in {f for f, _ in src}:
                        f.unlink()
                    times.append(perf_counter() - one)
                    print(tag, first, round(times[-1], 2), round(perf_counter() - timer, 1), flush=True)
                    if perf_counter() - timer + max(times) * 1.16 > 217:
                        break
            b.save(out / "progress.json", record)

    checks = run12.inspect_sources(emit())
    final = perf_counter()
    digest, repeats = b.join(out, p / (tag + ".mp4"))
    finish = perf_counter() - final
    record.update(
        checks=checks,
        repeats=repeats,
        sha=digest,
        finish=finish,
        wall=sum(x["wall"] for x in record["locks"]) + finish,
    )
    b.save(p / (tag + ".json"), record)
    print(tag, "finished", record["wall"], checks["veto"], repeats, flush=True)


if __name__ == "__main__":
    (r / "cache").mkdir(parents=True, exist_ok=True)
    for tag in sys.argv[1:]:
        scene_name, kind = tag.split("-")
        if kind == "ref":
            reference(scene_name)
        else:
            assert kind in ("64", "new")
            film(scene_name, kind == "new")
