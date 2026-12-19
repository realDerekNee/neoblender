"""Serial, locked, shot-level benchmark. The router never opens control images."""

from common11 import r, b, p, old
from gpu_guard import master
from audit11 import inspect_sources, witness
from time import perf_counter as clock, strftime
import json
import sys
import os
import shutil

keys = ("pendant", "tea", "quay")
trials = [16, 30, 59, 76, 103, 134, 146, 187, 201, 229]
binary = r / "rigid"


def fixed():
    return dict(
        source={
            x.name: b.digest(x)
            for x in sorted(p.iterdir())
            if x.suffix == ".py" or x.name in ["inputs.json", "PLAN.md"]
        },
        dependencies={f: b.digest(p.parent / "round10" / f) for f in ["guard.py", "bench.py", "paths.py"]},
        renderer=b.digest(binary),
        stock=b.digest(b.stock),
        rust=b.digest(p.parents[2] / "crates/neoblender-render/src/metal_post/transport.rs"),
        shader=b.digest(p.parents[2] / "crates/neoblender-render/src/metal_post/transport.metal"),
    )


def scene(k):
    if k not in keys:
        return old(k)
    d = r / k
    assert all(b.digest(d / name) == h for name, h in b.read(p / "inputs.json")[k]["inputs"].items())
    return d


def proposal(fd, d, folder, log):
    sources = []
    log["attempts"] = []
    for attempt in range(2):
        first = len(sources)
        a = folder / f"pass{attempt}.rgba"
        job, lines = b.run(
            fd,
            [binary, d, "1920", "1080", "4", "roll", "0", "240", a],
            a.with_suffix(".log"),
            NB_ANIM_TRANSPORT="16,queue1",
            NB_ANIM_SHOT_SPAN=f"{first},{240 - first}",
            NB_ANIM_TRANSPORT_TIMINGS="1",
            NB_ANIM_TRANSPORT_RIGID="1",
            NB_ANIM_TRANSPORT_RETRY="1",
        )
        for key, tag in [("ticks", "path_tick"), ("retries", "slot_retry"), ("report", "transport")]:
            job[key] = [json.loads(x[len(tag) + 1 :]) for x in lines if x.startswith(tag + " ")]
        size = a.stat().st_size if a.exists() else 0
        job.update(first=first, finished=size // b.N, tail=size % b.N)
        log["attempts"].append(job)
        if job["code"]:
            if any("no unambiguous translation tags" in x for x in lines):
                return [], ["unsupported_motion"]
            # The writer appends only after the corresponding commands have retired.
            if size // b.N + first >= 240:
                return [], ["incomplete_pass"]
            sources.extend((a, i) for i in range(size // b.N))
            continue
        if len(job["report"]) != 1:
            return [], ["missing_report"]
        z = job["report"][0]
        times = [x["frame"] for x in job["ticks"] if x["phase"] == "sample" and x["ok"]]
        if (
            size != (240 - first) * b.N
            or job["result"]["frames"] != 240 - first
            or z["radius"] != 16
            or (z["motion"] and not z["compensated"])
            or times != list(range(max(first - 16, 0), 240))
            or [x["frame"] for x in z["outputs"]] != list(range(first, 240))
        ):
            return [], ["invalid_provenance"]
        sources.extend((a, i) for i in range(240 - first))
        return sources, []
    return [], ["path_failure"]


def encode(fd, d, folder, tag, sources):
    folder.mkdir()
    groups = []
    jobs = []

    def seq():
        for first in range(0, 240, 20):
            q = folder / f"{first:03}"
            q.mkdir()
            batch = sources[first : first + 20] if sources else b.exact(fd, d, q, first, 20, jobs)
            rec = b.encode(q, first, batch)
            groups.append(rec)
            yield from batch
            if not sources:
                for x in set(a for a, _ in batch):
                    x.unlink()

    checks = inspect_sources(seq())
    sha, repeated = b.join(folder, p / (tag + ".mp4"))
    frames = [x["sha"] for g in groups for x in g["frames"]]
    bad = [i for i in range(1, len(frames)) if frames[i] == frames[i - 1]]
    if repeated or bad or len(set(frames)) != 240:
        checks["veto"].append("duplicate")
    return dict(
        tag=tag,
        groups=groups,
        stock_jobs=jobs,
        checks=checks,
        sha=sha,
        preview_repeats=repeated,
        raw_repeats=bad,
    )


def deliver(fd, k, d, auto):
    name = k if auto else k + "-64"
    print(strftime("%T"), "BEGIN", name, flush=True)
    work = r / ("deliver-" + name)
    work.mkdir()
    log = dict(scene=k, auto=auto, errors=[], veto=[], route="stock")
    t = clock()
    if auto:
        assert shutil.disk_usage(work).free > 240 * b.N + 350_000_000
        sources, reasons = proposal(fd, d, work, log)
        log["proposal_s"] = clock() - t
        if sources:
            check_start = clock()
            # Encode the rejected proposal too. Charge its cost so it can be scored independently.
            prop = encode(fd, d, work / "ring", k + "-proposal", sources)
            log["encode_check_s"] = clock() - check_start
            log["proposal"] = prop
            reasons.extend(prop["checks"]["veto"])
            sample = clock()
            reasons.extend(witness(fd, d, work, sources, log))
            log["audit_s"] = clock() - sample
            if not reasons:
                log["route"] = "ring"
                os.link(p / (k + "-proposal.mp4"), p / (k + ".mp4"))
                (p / (k + "-proposal.mp4")).unlink()
                prop["tag"] = k
        for x in work.glob("pass*.rgba"):
            x.unlink()
        log["veto"] = reasons
        log["decision_s"] = clock() - t
        b.save(work / "decision.json", log)
        print(strftime("%T"), k, "decision", log["route"], reasons, log["decision_s"], flush=True)
    if log["route"] == "stock":
        start = clock()
        log["native"] = encode(fd, d, work / "native", name, [])
        log["stock_s"] = clock() - start
    chosen = log["proposal"] if log["route"] == "ring" else log["native"]
    log["publishable"] = not chosen["checks"]["veto"]
    log["sha"] = chosen["sha"]
    log["wall"] = clock() - t
    log["discount"] = sum(
        max(0, j["seconds"] - j["confirmed_s"]) for j in chosen["stock_jobs"] if j["code"]
    )
    print(strftime("%T"), "DONE", name, log["wall"], log["publishable"], flush=True)
    b.save(p / (name + ".json"), log)


def references(fd, k, d):
    folder = r / (k + "-ref256")
    folder.mkdir()
    log = dict(jobs=[], hashes={})
    start = clock()
    for i in trials:
        jobs = log["jobs"]
        for src in b.exact(fd, d, folder, i, 2, jobs, "truth", True):
            dst = folder / src.name
            src.rename(dst)
            log["hashes"][dst.name] = b.digest(dst)
    log["wall"] = clock() - start
    b.save(p / (k + "-ref256.json"), log)
    print(strftime("%T"), "REFERENCES", k, log["wall"], flush=True)


def main():
    if sys.argv[1:] == ["freeze"]:
        assert not (p / "freeze.json").exists()
        b.save(p / "freeze.json", fixed())
        return
    assert b.read(p / "freeze.json") == fixed()
    for k in sys.argv[1:] or keys:
        assert k in keys or k in ("washer", "flacon")
        d = scene(k)
        with master("round11-" + k) as (fd, meter):
            for auto in (True, False):
                deliver(fd, k, d, auto)
            references(fd, k, d)
        b.save(p / (k + "-lock.json"), meter)


if __name__ == "__main__":
    main()
