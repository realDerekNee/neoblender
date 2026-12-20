"""One measured delivery at a time. Split only at self-contained 20-frame boundaries."""

from job13 import b, measure, p, t, r, v, run12
from time import perf_counter as clock
import sys
import counts13


def scene(k):
    d = v / k
    assert all(b.digest(d / n) == h for n, h in b.read(t / "inputs.json")[k]["inputs"].items())
    return d


def args_for(k, route):
    b.r = r
    if route in ("u16", "u8"):
        exe = r / "flat"
        assert b.digest(exe) == b.read(p / "flat-build.json")["exe"]
        return exe, int(route[1:]), "temporal", {}
    if route in ("b16", "b8"):
        exe = r / "temporal"
        assert b.digest(exe) == b.read(p / "denoise-build.json")["exe"]
        return exe, int(route[1:]), "temporal", {}
    assert route in ("a", "stack")
    exact = b.read(p / "equivalence.json")
    assert exact["eligible"][k] and exact["exe"] == b.digest(r / "local")
    exe = r / ("hybrid" if route == "stack" else "local")
    if route == "stack":
        assert b.digest(exe) == b.read(p / "hybrid-build.json")["exe"]
    return (
        exe,
        64,
        "raw64",
        dict(NB_ANIM_ORDERED_PACKET="4", NB_ANIM_PACKET_PROGRAM=exact["mode"], NB_ANIM_STABLE_SPP="12"),
    )


def render(fd, folder, d, first, args, rows):
    exe, spp, mode, env = args
    for idx in range(3):
        name = folder / f"take-{idx}.rgba"
        row, lines = b.run(
            fd,
            [exe, d, "1920", "1080", str(spp), mode, str(first), "20", name],
            name.with_suffix(".log"),
            **env,
        )
        success = (
            not row["code"]
            and row["result"]["frames"] == 20
            and row["result"]["spp"] == spp
            and name.stat().st_size == 20 * b.N
        )
        row.update(
            first=first,
            finished=20 if success else 0,
            source=name.name,
            retries=[s[:400] for s in lines if "retrying Metal shutter" in s],
        )
        rows.append(row)
        b.save(folder / "jobs.json", rows)
        if success:
            if mode == "temporal":
                a = row["result"]
                assert a["keys"] > 0 and a["observed"] > 0
                row["counters"] = counts13.parse(lines)
                row["verified"] = counts13.check(row["counters"], a)
                row["paths"] = row["verified"]["total"]
                if not row["verified"]["matched"]:
                    print("GPU counts differ", row["verified"], flush=True)
            else:
                assert [int(x.split()[1]) for x in lines if x.startswith("frame ") and " at " in x] == list(
                    range(first, first + 20)
                )
                row["local"] = [list(map(int, x.split()[1:])) for x in lines if x.startswith("stable_spp ")]
                row["program"] = [
                    list(map(int, (x.split()[1], x.split()[3])))
                    for x in lines
                    if x.startswith("ordered_packet ")
                ]
                assert len(row["local"]) == len(row["program"]) == 20
                row["paths"] = sum(x[0] for x in row["local"])
                if exe.name == "hybrid":
                    row["filter"] = [int(x.split()[1]) for x in lines if x.startswith("stack_reused ")]
                    assert len(row["filter"]) == 20 and sum(row["filter"]) > 0
            return [(name, i) for i in range(20)]
        if "unavailable temporal path" in (name.with_suffix(".log")).read_text():
            raise RuntimeError("temporal fallback")
        if name.exists():
            name.unlink()
    raise RuntimeError((first, rows[-1]))


def film(k, route):
    d = scene(k)
    args = args_for(k, route)
    name = k + "-" + route
    out = r / name
    out.mkdir()
    (r / "cache").mkdir(exist_ok=True)
    groups = []
    jobs = []
    locks = []
    stages = []

    def emit():
        while len(groups) < 12:
            with measure(name + f"-F{20 * len(groups):03}") as (fd, meter):
                begin = clock()
                locks.append(meter)
                times = []
                while len(groups) < 12:
                    now = clock()
                    first = len(groups) * 20
                    folder = out / f"{first:03}"
                    folder.mkdir()
                    rows = []
                    src = render(fd, folder, d, first, args, rows)
                    jobs.extend(rows)
                    record = b.encode(folder, first, src)
                    groups.append(record)
                    for i in [16, 103, 229]:
                        if first <= i < first + 20:
                            (out / f"G{i:03}.rgba").write_bytes(b.pixels(src[i - first]))
                    b.save(folder / "receipt.json", dict(jobs=rows, encoded=record))
                    yield from src
                    src[0][0].unlink()
                    times.append(clock() - now)
                    print(name, first, round(times[-1], 2), "s", rows[-1]["paths"], flush=True)
                    if clock() - begin + max(30, max(times) * 1.4) > 212:
                        break
                stages.append(clock() - begin)
            b.save(out / "locks.json", locks)

    checks = run12.inspect_sources(emit())
    final = clock()
    sha, repeats = b.join(out, p / (name + ".mp4"))
    hashes = [x["sha"] for g in groups for x in g["frames"]]
    if repeats or len(set(hashes)) != 240:
        checks["veto"].append("duplicate")
    finish = clock() - final
    wall = sum(m["wall"] for m in locks) + finish
    rec = dict(
        tag=name,
        sha=sha,
        scene=k,
        route=route,
        exe=b.digest(args[0]),
        request=args[1],
        env=args[3],
        locks=locks,
        stages=stages,
        wall=wall,
        finish=finish,
        checks=checks,
        groups=groups,
        jobs=jobs,
        repeats=repeats,
    )
    b.save(p / (name + ".json"), rec)
    print(name, wall, checks["veto"], flush=True)


if __name__ == "__main__":
    for label in sys.argv[1:]:
        film(*label.split("-"))
