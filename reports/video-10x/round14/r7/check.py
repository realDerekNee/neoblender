"""Offline checks on the selected movie and its own reference, with R6 deltas for context."""

import json
import sys
from build_port import docs, scratch, read, version

sys.path.insert(0, str(docs.parent))
import score14 as s  # noqa: E402

s.p = s.g.p = docs
s.r = s.g.r = scratch
s.g.references = s.references
s.g.audit = s.audit


def queue(verify):
    receipts = [read(docs / "physics/lease.json")]
    for tag in ("attic", "attic-ref256", "attic-64"):
        receipts.extend(s.read(tag)["locks"])
    receipts.sort(key=lambda row: row["begin"])
    events = list(map(json.loads, (docs / "handoffs.jsonl").read_text().splitlines()))
    prior = docs.parent if version == "R7" else docs.parent / "r7"
    previous = json.loads((prior / "handoffs.jsonl").read_text().splitlines()[-1])["at"]
    rows = []
    for m, a, b in zip(receipts, events[::2], events[1::2], strict=True):
        s.lock(m)
        assert a["task"] == b["task"] == m["task"]
        assert a["inode"] == m["inode"] and a["begin"] == m["begin"]
        assert a["event"] == "acquired" and b["event"] == "released" and m["end"] <= b["at"]
        delay = a["handoff"]["ready"] - previous
        assert delay >= 30
        previous = b["at"]
        row = {k: m[k] for k in ("task", "begin", "end", "wall", "wait", "deadline_s", "inode")}
        rows.append(dict(**row, delay=delay))
    s.g.store("locks.csv", rows, verify)
    print(
        version,
        len(rows),
        "tickets, max",
        max(x["wall"] for x in rows),
        "min delay",
        min(x["delay"] for x in rows),
    )


def compare(verify):
    rows = []
    arms = [("R6", docs.parent), ("R7", docs.parent / "r7")]
    if version == "R8":
        arms.append(("R8", docs))
    for tag, folder in arms:
        scores = s.q.table(folder / "attic-quality.csv")
        stages = s.q.table(folder / "attic-stages.csv")
        (summary,) = s.q.table(folder / "attic-result.csv")
        row = dict(
            revision=tag,
            wall_base=summary["base"],
            wall_new=summary["wall"],
            speed=summary["speed"],
            average_spp=summary["avg_spp"],
            continuous=summary["continuous"],
            quality=summary["accepted"],
            ten_x=summary["ten_x"],
        )
        for group in ("main", "extra", "gate"):
            a, b = [t for t in scores if t["group"] == group]
            assert (a["method"], b["method"]) == ("base", "new")
            if group == "gate":
                row["center_mae_delta"] = float(b["roi"]) - float(a["roi"])
            else:
                for measure in ("psnr", "ssim"):
                    row[group + "_" + measure + "_delta"] = float(b[measure]) - float(a[measure])
                row[group + "_temporal_ratio"] = float(b["tmae"]) / float(a["tmae"])
        for region in ("metal", "eye"):
            a, b = [t for t in stages if t["region"] == region and t["version"] == "decoded"]
            assert (a["arm"], b["arm"]) == ("base", "new")
            row[region + "_edge_mae_delta"] = float(b["edge_mae"]) - float(a["edge_mae"])
        rows.append(row)
        print(row)
    s.g.store("comparison.csv", rows, verify)


if __name__ == "__main__":
    from stages14 import analyze
    from sensitivity14 import pairs
    from center14 import study
    from media14 import validate
    from breakdown14 import work, cost

    verify = "--verify" in sys.argv
    queue(verify)
    analyze("attic", verify)
    study("attic", (16, 103, 229), "attic-center.csv", verify)
    pairs("attic", verify)
    s.g.store("budget.csv", [cost("attic", work("attic", verify), verify)], verify)
    compare(verify)
    validate("attic", verify)
