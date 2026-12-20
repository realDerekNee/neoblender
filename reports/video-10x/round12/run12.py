"""Pre-registered R12. Only the two private renderings may vote in the early decision."""

from common12 import p, r, q, b, master
from sentry12 import times
from audit11 import inspect_sources
import run11
import numpy as np
from time import perf_counter as clock, strftime
import sys
import shutil
import hashlib
import subprocess

keys = ("attic", "cone", "cloister")
width = 4
b.stock = r / "frozen"
run11.p = p
run11.r = r


def fixed():
    files = [
        p / n
        for n in [
            "PLAN.md",
            "inputs.json",
            "common12.py",
            "sentry12.py",
            "run12.py",
            "grade12.py",
            "inputs12.py",
            "extract12.py",
            "export12.sh",
        ]
    ]
    files.extend(
        q / n
        for n in [
            "common11.py",
            "run11.py",
            "inputs11.py",
            "audit11.py",
            "grade11.py",
            "gpu_guard.py",
            "locknotify.py",
        ]
    )
    files.extend(
        q.parent / n
        for n in [
            "round10/guard.py",
            "round10/bench.py",
            "round10/grade10.py",
            "round9/grade9.py",
            "round8/gate8.py",
            "round7/ship.py",
            "round6/assess6.py",
        ]
    )
    root = p.parents[2]
    files.extend(
        root / "crates" / n
        for n in [
            "neoblender-cli/examples/film.rs",
            "neoblender-render/src/metal_pt.rs",
            "neoblender-render/src/metal_pt.metal",
            "neoblender-render/src/pathtracer.rs",
            "neoblender-render/src/metal_post/transport.rs",
            "neoblender-render/src/metal_post/transport.metal",
        ]
    )
    seal = p / "freeze.json"
    digests = {}
    original = b.read(seal) if seal.exists() else None
    historical = original and original["engine_commit"].startswith("5daa2a5")
    for file in files:
        if file.name == "locknotify.py" and not historical:
            continue
        name = str(file.relative_to(root))
        if historical and file.name in (
            "run12.py",
            "grade12.py",
            "bench.py",
            "grade10.py",
            "grade11.py",
            "gpu_guard.py",
            "locknotify.py",
        ):
            blob = subprocess.check_output(["git", "show", "b6fda92:" + name], cwd=root)
            digests[name] = hashlib.sha256(blob).hexdigest()
        else:
            digests[name] = b.digest(file)
    rev = (
        b.read(seal)["engine_commit"]
        if seal.exists()
        else subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    )
    for path in digests:
        if path.startswith("crates/"):
            blob = subprocess.check_output(["git", "show", rev + ":" + path], cwd=root)
            sealed = hashlib.sha256(blob).hexdigest()
            if not seal.exists():
                assert digests[path] == sealed
            digests[path] = sealed
    return dict(source=digests, engine_commit=rev, renderer=b.digest(b.stock))


def raw(fd, d, folder, label, w, h, i, n, packet):
    jobs = []
    for attempt in range(12):
        filename = folder / f"{label}-{i:03}-{attempt}.rgba"
        row, lines = b.run(
            fd,
            [b.stock, d, str(w), str(h), "64", "raw64", str(i), str(n), filename],
            filename.with_suffix(".log"),
            NB_ANIM_ORDERED_PACKET=str(packet),
        )
        frames = [int(s.split()[1]) for s in lines if s.startswith("frame ") and " at " in s]
        config = [
            list(map(int, (s.split()[1], s.split()[3]))) for s in lines if s.startswith("ordered_packet ")
        ]
        retries = [s[:400] for s in lines if "retrying Metal shutter" in s]
        valid = (
            not row["code"]
            and row["result"]["frames"] == n
            and row["result"]["spp"] == 64
            and frames == list(range(i, i + n))
            and filename.stat().st_size == w * h * n * 4
        )
        row.update(
            first=i,
            count=n,
            finished=n if valid else 0,
            confirmed=frames,
            config=config,
            retries=retries,
            spp=64,
            source=filename.name,
        )
        jobs.append(row)
        if valid:
            return [(filename, j) for j in range(n)], jobs
        # Do not splice a second process with an empty denoiser history into a GOP.
        # Both arms discard every pixel of a failed batch.
        if filename.exists():
            filename.unlink()
    raise RuntimeError((label, i, jobs[-1]))


def configuration(row, packet):
    if packet == 1:
        return not row["config"]
    return len(row["config"]) == row["finished"] and all(
        size == packet and mask > 0 for size, mask in row["config"]
    )


def fingerprint(a, b0):
    h, w = a.shape[:2]
    delta = np.abs(a[..., :3].astype("i2") - b0[..., :3].astype("i2"))
    luminance = delta @ np.asarray([0.2126, 0.7152, 0.0722], dtype="f")
    tiles = luminance.reshape(18, h // 18, 32, w // 32).mean((1, 3))
    return dict(
        mae=float(luminance.mean()),
        p999=float(np.quantile(luminance, 0.999)),
        centre=float(luminance[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean()),
        tile=float(tiles.max()),
        border=float(
            max(luminance[0].mean(), luminance[-1].mean(), luminance[:, 0].mean(), luminance[:, -1].mean())
        ),
        exact=bool(np.array_equal(a, b0)),
        max_chan=int(delta.max()),
    )


def preflight(fd, d, root):
    rows = []
    for i in times:
        # Same integration and exposure at each resolution. Never compare a thumbnail against full size.
        w, h = (1920, 1080) if i == times[-1] else (512, 288)
        out = []
        jobs = []
        for label, packet in [("ordinary", 1), ("ordered", width)]:
            sources, runs = raw(fd, d, root, label, w, h, i, 1, packet)
            jobs.extend(runs)
            out.append(sources[0][0])
        diff = fingerprint(*(np.fromfile(f, "u1").reshape(h, w, 4) for f in out))
        veto = []
        if not configuration(jobs[-1], width):
            veto.append("unsupported")
        if (
            diff["mae"] > 0.04
            or diff["centre"] > 0.04
            or diff["p999"] > 2
            or diff["tile"] > 1
            or diff["border"] > 1
        ):
            veto.append("pixel_mismatch")
        rows.append(dict(frame=i, w=w, h=h, jobs=jobs, stats=diff, sha=list(map(b.digest, out)), veto=veto))
        print(strftime("%T"), "PROBE", i, diff, veto, flush=True)
    return rows


def film(fd, d, folder, name, packet):
    folder.mkdir()
    groups = []
    jobs = []
    veto = []

    def seq():
        for first in range(0, 240, 20):
            chunk = folder / f"{first:03}"
            chunk.mkdir()
            batch, runs = raw(fd, d, chunk, "take", 1920, 1080, first, 20, packet)
            jobs.extend(runs)
            if not configuration(runs[-1], packet):
                veto.append("schedule_not_applied")
            record = b.encode(chunk, first, batch)
            groups.append(record)
            b.save(chunk / "receipt.json", dict(jobs=runs, encoding=record))
            yield from batch
            batch[0][0].unlink()

    checks = inspect_sources(seq())
    sha, repeated = b.join(folder, p / (name + ".mp4"))
    hashes = [f["sha"] for g in groups for f in g["frames"]]
    bad = [i for i in range(1, 240) if hashes[i] == hashes[i - 1]]
    if repeated or bad or len(set(hashes)) != 240:
        veto.append("duplicate")
    checks["veto"].extend(veto)
    return dict(
        tag=name,
        groups=groups,
        stock_jobs=jobs,
        checks=checks,
        sha=sha,
        preview_repeats=repeated,
        raw_repeats=bad,
    )


def deliver(fd, k, d, automatic):
    name = k if automatic else k + "-64"
    root = r / ("deliver-" + name)
    root.mkdir()
    assert not (p / (name + ".mp4")).exists()
    print(strftime("%T"), "BEGIN", name, flush=True)
    log = dict(scene=k, auto=automatic, route="ordinary", veto=[])
    start = clock()
    if automatic:
        rows = log["early"] = preflight(fd, d, root)
        log["veto"] = [(row["frame"], row["veto"]) for row in rows if row["veto"]]
        log["preflight_s"] = clock() - start
        b.save(root / "preflight.json", log)
        if not log["veto"]:
            log["route"] = "ordered"
            log["candidate"] = film(fd, d, root / "ordered", name, width)
            if log["candidate"]["checks"]["veto"]:
                log["veto"] += log["candidate"]["checks"]["veto"]
                log["route"] = "ordinary"
                (p / (name + ".mp4")).rename(p / (name + "-rejected.mp4"))
                log["candidate"]["tag"] = name + "-rejected"
    if log["route"] == "ordinary":
        log["native"] = film(fd, d, root / "ordinary", name, 1)
    selected = log["candidate"] if log["route"] == "ordered" else log["native"]
    log["publishable"] = not selected["checks"]["veto"]
    log["sha"] = selected["sha"]
    log["wall"] = clock() - start
    log["discount"] = sum(x["seconds"] for x in selected["stock_jobs"] if not x["finished"])
    b.save(p / (name + ".json"), log)
    print(strftime("%T"), "END", name, log["route"], log["wall"], log["publishable"], flush=True)


def main():
    if sys.argv[1:] == ["freeze"]:
        assert not (p / "freeze.json").exists()
        b.save(p / "freeze.json", fixed())
        return
    saved = b.read(p / "freeze.json")
    assert saved == fixed()
    for k in keys:
        assert saved == fixed()
        d = r / k
        assert all(b.digest(d / n) == v for n, v in b.read(p / "inputs.json")[k]["inputs"].items())
        dest = p / (k + "-lock.json")
        if dest.exists():
            continue
        assert not (p / (k + ".json")).exists()
        assert shutil.disk_usage(d).free > 700_000_000
        # After the requested inter-job cooldown was introduced, also yield
        # between the three transactions. Queue time is outside every timer.
        sessions = []
        for phase in ("ordered", "ordinary", "truth"):
            with master("R12-" + k + "-" + phase) as (fd, meter):
                if phase == "truth":
                    run11.references(fd, k, d)
                else:
                    deliver(fd, k, d, phase == "ordered")
            sessions.append(meter)
            b.save(p / (k + "-sessions.json"), sessions)
        b.save(
            dest,
            dict(
                begin=sessions[0]["begin"],
                end=sessions[-1]["end"],
                wall=sum(m["wall"] for m in sessions),
                sessions=sessions,
            ),
        )


if __name__ == "__main__":
    main()
