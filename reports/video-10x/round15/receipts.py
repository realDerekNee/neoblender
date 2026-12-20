"""Cross-check R15 FIFO receipts, group-level decisions and pilot-to-film reproducibility."""

import json
import sys
from offline15 import score, docs, g, keys, read, delivery


def clips(k, verify):
    plan = read("Q-tests")
    full, _ = delivery(k, k)
    assert plan["exe"] == full["exe"] == read("frozen")["exe"]
    data = []
    for pilot in plan["cases"]:
        if pilot["key"] != k:
            continue
        first = pilot["first"]
        group = full["groups"][first // 20]
        (job,) = [t for t in full["jobs"] if t["first"] == first and t["finished"]]
        assert job["surface_history"] == pilot["static"]
        data.append(
            dict(
                scene=k,
                first=first,
                surface=pilot["static"],
                pilot_paths=pilot["paths"],
                film_paths=job["paths"],
                same_paths=pilot["paths"] == job["paths"],
                same_group_bytes=pilot["sha"] == group["sha"],
                pilot=pilot["sha"],
                film=group["sha"],
            )
        )
    assert len(data) == (4 if k == "attic" else 1)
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
