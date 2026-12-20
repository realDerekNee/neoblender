"""Read existing R15 receipts at the Mac mini handoff. No GPU, movie decode, or compression."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

docs = Path(__file__).resolve().parent
work = docs.parents[2] / ".experiment/r15"
partial = docs / "coverage"
sys.path.insert(0, str(docs.parent / "round13"))
import counts13  # noqa: E402

tz = ZoneInfo("Asia/Taipei")
limit = datetime(2026, 12, 21, 9, tzinfo=tz).timestamp()
area = 1920 * 1080
shots = ("attic", "cloister", "cone")
arms = [k + s for k in shots for s in ("-64", "")]


def read(path):
    return json.loads(path.read_text())


def receipt(tag, action):
    path = docs / (tag + ".json")
    if path.exists():
        return read(path), True
    old = partial / (tag + ".json")
    current = work / tag / "progress.json"
    if action == "verify":
        current = old
    if not current.exists():
        return None, False
    entry = read(current)
    if action == "collect":
        old.write_bytes(current.read_bytes())
        for job in entry["jobs"]:
            name = f"{tag}/{job['first'] // 20 * 20:03}/{job['file']}"
            out = partial / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes((work / name).read_bytes())
    return entry, False


def report(tag, item, complete, action):
    control = tag.endswith("-64")
    build = read(docs / ("base-build.json" if control else "candidate-build.json"))
    n = total = retries = rejected = 0
    wall = finish = 0.0
    if item:
        assert item["tag"] == tag and item["exe"] == build["exe"]
        frames = [x for block in item["groups"] for x in block["frames"]]
        n = len(frames)
        assert all(len(group["frames"]) == 20 for group in item["groups"]) and 0 < n <= 240
        assert [x["frame"] for x in frames] == list(range(n))
        assert [(x["file"], x["index"], x["frame"]) for x in frames] == [
            (j["source"], i, j["first"] + i) for j in item["jobs"] for i in range(j["finished"])
        ]
        wall = sum(m["wall"] for m in item["locks"])
        if complete:
            assert n == 240 and (docs / (tag + ".mp4")).is_file()
            finish = item["finish"]
            assert abs(item["wall"] - (wall + finish)) < 1e-5
        else:
            assert "wall" not in item
        for j in item["jobs"]:
            lines = None
            if not complete:
                root = work if action == "live" else partial
                f = root / tag / f"{j['first'] // 20 * 20:03}" / j["file"]
                lines = f.read_text(errors="replace").splitlines()
            if control:
                if lines is not None:
                    assert [
                        list(map(int, s.split()[1:])) for s in lines if s.startswith("verified_shutter ")
                    ] == j["verified"]
                    assert [s[:350] for s in lines if "retrying Metal shutter" in s] == j["retries"]
                    assert [
                        int(s.split()[1]) for s in lines if s.startswith("frame ") and " at " in s
                    ] == list(range(j["first"], j["first"] + j["finished"]))
                assert j["verified"][: j["finished"]] == [[area, 64]] * j["finished"] and j["spp"] == 64
                total += area * 64 * j["finished"]
                retries += len(j["retries"]) + int(bool(j["code"]))
            else:
                if lines is not None:
                    assert counts13.parse(lines) == j["counters"]
                if not j["finished"]:
                    retries += 1
                    rejected += sum(x["done"] for x in j["counters"])
                    continue
                c = counts13.check(j["counters"], j["result"])
                assert c == j["verified"] and c["matched"] and c["total"] == j["paths"]
                assert j["finished"] == 20
                total += c["total"]
    return dict(
        stream=tag,
        complete=complete,
        frames=n,
        groups=n // 20,
        held_s=wall,
        finish_s=finish if complete else "",
        wall_s=item["wall"] if complete else "",
        retries=retries,
        delivered_paths=total,
        spp=total / (area * n) if n else "",
        discarded_observed_paths=rejected if not control else "",
    )


def density(tag, item, row):
    """Account for every successful pixel, with low-resolution guides kept separate."""
    counts = Counter()
    guided = 0
    for job in item["jobs"]:
        if not job["finished"]:
            continue
        for ctr in job["counters"]:
            hist = {int(level): n for level, n in ctr["hist"].items()}
            assert sum(hist.values()) == ctr["checked"]
            assert sum(level * n for level, n in hist.items()) == ctr["done"]
            if ctr["kind"] == "guide":
                guided += ctr["done"]
            else:
                assert ctr["kind"] == "observed"
                counts.update(hist)
    pixels = row["frames"] * area
    paths = sum(spp * n for spp, n in counts.items())
    assert sum(counts.values()) == pixels and paths + guided == row["delivered_paths"]
    assert guided == row["frames"] * (320 * 180 * 4)
    for spp, count in sorted(counts.items()):
        yield dict(
            stream=tag,
            frames=row["frames"],
            level=spp,
            pixels=count,
            paths=count * spp,
            pixel_share=count / pixels,
            path_share=count * spp / (paths + guided),
            spp_contribution=count * spp / pixels,
        )
    yield dict(
        stream=tag,
        frames=row["frames"],
        level="guide",
        pixels="",
        paths=guided,
        pixel_share="",
        path_share=guided / (paths + guided),
        spp_contribution=guided / pixels,
    )


def stamp(t):
    return datetime.fromtimestamp(t, tz).isoformat(timespec="milliseconds")


def write(name, rows, action):
    if action == "collect":
        with (docs / name).open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            wr.writeheader()
            wr.writerows(rows)
    elif action == "verify":
        with (docs / name).open(newline="") as f:
            assert list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in rows]


def main(action):
    if action == "collect":
        partial.mkdir(exist_ok=True)
    taken = {}
    tiers = []
    rows = []
    for tag in ["Q-tests"] + [k + "-ref256" for k in shots] + arms:
        item, complete = receipt(tag, action)
        if tag in arms:
            row = report(tag, item, complete, action)
            rows.append(row)
            if tag in shots and row["frames"]:
                tiers.extend(density(tag, item, row))
            print(
                tag,
                row["frames"],
                "complete",
                complete,
                "held_s",
                round(row["held_s"], 3),
                "spp",
                round(row["spp"] or 0, 3),
                "retries",
                row["retries"],
            )
        if item:
            for m in item["locks"]:
                key = (m["task"], m["begin"])
                assert key not in taken
                taken[key] = (tag, m)
    write("coverage.csv", rows, action)
    write("tiers.csv", tiers, action)
    events = [json.loads(x) for x in (docs / "handoffs.jsonl").read_text().splitlines() if x.strip()]
    locks = []
    previous = None
    for (task, start), (tag, m) in sorted(taken.items(), key=lambda x: x[0][1]):
        assert start < limit and m["exclusive"] and m["shlock"] and 0 < m["wall"] < m["deadline_s"] == 240
        assert abs(m["end"] - start - m["wall"]) < 1.0e-6
        assert m["handoff"]["ready"] - m["handoff"]["previous_release_or_receipt"] >= 30
        if previous is not None:
            assert start >= previous + 30
        previous = m["end"]
        reused = tag in ("attic-ref256", "attic-64")
        if not reused:
            (match,) = [i for i, e in enumerate(events) if e.get("begin") == start and e["task"] == task]
            entry, release = events[match : match + 2]
            assert entry["pid"] == m["pid"] and entry["inode"] == m["inode"]
            assert release["event"] == "released" and release["task"] == task and release["at"] >= m["end"]
        locks.append(
            dict(
                stream=tag,
                task=task,
                reused=reused,
                start_taipei=stamp(start),
                end_taipei=stamp(previous),
                wait_s=m["wait"],
                held_s=m["wall"],
                pid=m["pid"],
                inode=m["inode"],
            )
        )
    acquired = [e for e in events if e["event"] == "acquired"]
    for e in acquired:
        assert e["begin"] < limit
    if action != "live":
        assert len(acquired) == sum(not x["reused"] for x in locks)
    # On cancellation while still in FIFO, fair_master can write an unmatched
    # 'released' marker. Only keys with an actual acquisition count as leases.
    write("locks.csv", locks, action)
    print(
        "R15 tickets",
        len(acquired),
        "max_s",
        round(max(t["held_s"] for t in locks if not t["reused"]), 3),
        "last",
        stamp(max(e["begin"] for e in acquired)),
        "release-only markers",
        sum(e["event"] == "released" for e in events) - len(acquired),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["live", "collect", "verify"])
    main(ap.parse_args().action)
