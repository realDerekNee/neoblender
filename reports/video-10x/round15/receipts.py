"""Cross-check R15 FIFO receipts, group-level decisions and pilot-to-film reproducibility."""

import json
import sys
from zipfile import ZipFile
from pathlib import Path

from development import check
from offline15 import score, docs, g, keys, read, delivery


def clips(k, verify):
    plan = read("Q-tests")
    full, _ = delivery(k, k)
    assert plan["exe"] == full["exe"] == read("frozen")["exe"]
    data = []
    replay = []
    decoded = enumerate(g.frames(docs / (k + ".mp4")))
    for pilot in sorted(plan["cases"], key=lambda v: v["first"]):
        if pilot["key"] != k:
            continue
        first = pilot["first"]
        group = full["groups"][first // 20]
        (job,) = [t for t in full["jobs"] if t["first"] == first and t["finished"]]
        assert job["surface_history"] == pilot["static"]
        with ZipFile(docs / f"Q-{k}-tests.zip") as z:
            observed = {Path(f).name: z.read(f) for f in z.namelist() if f.startswith(f"{k}-{first}/")}
        frames, earlier, _ = check(observed, pilot, read("Q-build"))
        counts = json.loads(observed["jobs.json"])[-1]["counters"]
        for j, rgb in decoded:
            if j < first:
                continue
            slot = j - first
            diff = abs(frames[slot].astype("i2") - rgb)
            replay.append(
                dict(
                    first=first,
                    frame=j,
                    same_source=earlier[slot]["sha"] == group["frames"][slot]["sha"],
                    same_decoded=not diff.any(),
                    decoded_mae=float(diff.mean()),
                    decoded_max=int(diff.max()),
                )
            )
            if slot == 19:
                break
        recent = replay[-20:]
        assert [x["frame"] for x in recent] == list(range(first, first + 20))
        data.append(
            dict(
                scene=k,
                first=first,
                surface=pilot["static"],
                pilot_paths=pilot["paths"],
                film_paths=job["paths"],
                same_paths=pilot["paths"] == job["paths"],
                same_group_bytes=pilot["sha"] == group["sha"],
                same_counters=counts == job["counters"],
                source_matches=sum(t["same_source"] for t in recent),
                decoded_matches=sum(t["same_decoded"] for t in recent),
                decoded_mae=sum(t["decoded_mae"] for t in recent) / 20,
                decoded_max=max(t["decoded_max"] for t in recent),
                pilot=pilot["sha"],
                film=group["sha"],
            )
        )
    assert len(data) == (4 if k == "attic" else 1)
    for _ in decoded:
        pass
    assert len(replay) == 20 * len(data)
    g.store(k + "-replay-frames.csv", replay, verify)
    g.store(k + "-replay.csv", data, verify)
    print(k, "identical pilots", sum(x["same_group_bytes"] for x in data), "/", len(data))


def ledger(verify):
    logs = []
    for tag in ["Q-tests"] + [k + s for k in keys for s in ("-ref256", "-64", "")]:
        for ticket in read(tag)["locks"]:
            score.lock(ticket)
            logs.append(
                dict(
                    stream=tag,
                    reused=tag in ("attic-ref256", "attic-64"),
                    **{
                        key: ticket[key]
                        for key in ("task", "begin", "end", "pid", "wall", "wait", "deadline_s", "inode")
                    },
                )
            )
    logs.sort(key=lambda t: t["begin"])
    assert all(prev["end"] + 30 <= nxt["begin"] for prev, nxt in zip(logs, logs[1:]))
    entries = [json.loads(x) for x in (docs / "handoffs.jsonl").read_text().splitlines()]
    fresh = [x for x in logs if not x["reused"]]
    assert len(entries) == 2 * len(fresh)
    for row, a, b in zip(fresh, entries[::2], entries[1::2], strict=True):
        assert row["task"] == a["task"] == b["task"]
        assert a["event"] == "acquired" and b["event"] == "released"
        assert (a["pid"], a["begin"], a["inode"]) == (row["pid"], row["begin"], row["inode"])
        assert b["at"] >= row["end"]
    g.store("locks.csv", logs, verify)
    print(
        len(fresh),
        "new tickets, longest",
        max(t["wall"] for t in fresh),
        "s, waiting",
        sum(t["wait"] for t in fresh),
        "s, held",
        sum(t["wall"] for t in fresh),
        "s",
    )


if __name__ == "__main__":
    verify = "--verify" in sys.argv
    for k in [a for a in sys.argv[1:] if a in keys] or keys:
        clips(k, verify)
    if "--all" in sys.argv:
        ledger(verify)
