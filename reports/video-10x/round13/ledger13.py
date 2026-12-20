"""Cross-check private handoff, machine FIFO receipts, source parity and measured budgets."""

import csv
from io import StringIO
import json
import sys
from score13 import audit, read, p, q


def save(file, rows):
    data = StringIO()
    writer = csv.DictWriter(data, fieldnames=list(rows[0].keys()), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if "--verify" in sys.argv:
        assert file.read_text() == data.getvalue(), file.name
    else:
        file.write_text(data.getvalue())


def parity():
    eq = read(p / "equivalence.json")
    trials = eq["comparisons"]
    assert eq["pass"] and eq["mode"] in ("lobes", "common", "scalar")
    rows = []
    for k in ("cone", "attic", "cloister"):
        film = [x for x in trials if x["scene"] == k]
        ref = {x["first"]: x for x in film if x["mode"] == "ordinary"}
        assert sorted(ref.keys()) == [0, 100, 220]
        for mode in ("ordinary", "legacy", "lobes", "common", "scalar"):
            group = [x for x in film if x["mode"] == mode and not x["probe"]]
            if not group:
                continue
            assert [x["first"] for x in group] == [100, 0, 220]
            for x in group:
                assert x["identical"] == (x["sha"] == ref[x["first"]]["sha"])
                assert [a == b for a, b in zip(x["sha"], ref[x["first"]]["sha"], strict=True)] == [
                    n == 0 for n in x["changed"]
                ]
                assert x["job"]["result"]["frames"] == len(x["sha"]) and not x["job"]["code"]
            x = group[0]
            entries = [n for trial in group for n in trial["changed"]]
            assert len(entries) == 6
            summary = dict(
                scene=k,
                mode=mode,
                mask=x["config"][0][1] if x["config"] else 0,
                matching=entries.count(0),
                frames=len(entries),
                vs_frozen=sum(t["vs_r12"] for t in group),
                changed_pixels=sum(entries),
                F100_color=x["aov"]["c"]["changed"],
                F100_max_abs=x["aov"]["c"]["max_change"],
                F100_albedo=x["aov"]["a"]["changed"],
                F100_normal=x["aov"]["n"]["changed"],
                F100_depth=x["aov"]["n"]["aux"],
                F100_RGBA=entries[0],
            )
            rows.append(summary)
        picked = "legacy" if eq["mode"] == "lobes" and k == "attic" else eq["mode"]
        assert next(row for row in rows if row["scene"] == k and row["mode"] == picked)["matching"] == 6
        (probe,) = [x for x in film if x["probe"]]
        assert probe["mode"] == eq["mode"] and probe["changed"][0] == 0 and probe["local"][0][1] == 0
        assert all(x[0] == 1920 * 1080 * 64 - (64 - x[3]) * x[1] for x in probe["local"])
        if k == "cone":
            assert all(x[2] > 0 for x in probe["local"][1:])
    save(p / "shader-check.csv", rows)


def ledger():
    entries = [
        read(p / (tag + ".json"))["lock"] for tag in ("cloister-ref256", "cone-replay", "equivalence")
    ]
    budgets = []
    traces = []
    for name in sorted(p.glob("*-result.csv")):
        tag = name.stem.removesuffix("-result")
        if tag == "cloister":
            continue
        info = audit(tag)
        src = read(p / (tag + ".json"))
        entries.extend(src["locks"])
        jobs = [j for j in src["jobs"] if j["finished"]]
        px = 1920 * 1080 * 240
        a = tag.endswith(("-a", "-stack"))

        def total(field):
            if field == "history":
                return sum(j["result"].get(field, 0) for j in jobs)
            return sum(j["verified"]["done"][field] for j in jobs) if not a else 0

        for job in jobs:
            for stage, x in enumerate(job.get("counters", [])):
                traces.append(
                    dict(
                        clip=tag,
                        gop=job["first"],
                        stage=stage,
                        kind=x["kind"],
                        pixels=x["checked"],
                        gpu_total=x["done"],
                        wrong=x["wrong"],
                        histogram=" ".join(
                            k + "=" + str(n) for k, n in sorted(x["hist"].items(), key=lambda v: int(v[0]))
                        ),
                    )
                )
            for stage, (paths, used, protected, fresh) in enumerate(job.get("local", [])):
                traces.append(
                    dict(
                        clip=tag,
                        gop=job["first"],
                        stage=stage,
                        kind="prefix",
                        pixels=1920 * 1080,
                        gpu_total=paths,
                        wrong=0,
                        histogram=f"{fresh}={used} 64={1920 * 1080 - used}",
                    )
                )

        budgets.append(
            dict(
                clip=tag,
                requested=src["request"],
                wall=info["wall"],
                speed=info["speed"],
                shutter_seconds=info["render"],
                other_seconds=info["wall"] - info["render"],
                path_spp=info["avg_spp"],
                reduction=info["path_ratio"],
                pt_paths=info["paths"],
                agreed=info["counts_ok"],
                primary_hits_extra=px if tag.endswith("-stack") or not a else 0,
                observation=total("observed") if not a else info["paths"],
                guide=total("guide"),
                repair=total("repairs"),
                local_borrow=sum(x[1] for j in jobs for x in j.get("local", [])) / px if a else "",
                swept_guard=sum(x[2] for j in jobs for x in j.get("local", [])) / px if a else "",
                filter_borrow=(total("history") + sum(sum(j.get("filter", [])) for j in jobs)) / px
                if not tag.endswith("-a")
                else "",
                retries=info["retries"],
            )
        )
        assert budgets[-1]["pt_paths"] == sum(budgets[-1][x] for x in ("observation", "guide", "repair"))
    if traces:
        save(p / "actual-paths.csv", traces)
    if budgets:
        save(p / "budgets.csv", budgets)
    entries.sort(key=lambda x: x["begin"])
    history = [json.loads(line) for line in (p / "handoffs.jsonl").read_text().splitlines()]
    rows = []
    end = None
    for m in entries:
        q.check_lock(m)
        assert m["method"] == "shared gpu_lock FIFO + verified flock"
        assert m["wall"] < m["deadline_s"] == 240
        assert any(
            r.get("begin") == m["begin"] and r["pid"] == m["pid"] and r["task"] == m["task"]
            for r in history
        )
        assert any(
            r.get("event") == "released" and r["task"] == m["task"] and 0 <= r["at"] - m["end"] < 2
            for r in history
        )
        assert m["begin"] >= m["handoff"]["ready"] >= m["handoff"]["previous_release_or_receipt"] + 30
        if end is not None:
            assert m["begin"] >= end + 30
        rows.append(
            dict(
                task=m["task"],
                queue=m["wait"],
                held=m["wall"],
                cooldown=m["handoff"]["cooldown"],
                separation=m["begin"] - end if end is not None else "",
                pid=m["pid"],
                inode=m["inode"],
            )
        )
        end = m["end"]
    save(p / "locks.csv", rows)
    print(
        len(entries),
        "tickets, max hold",
        max(x["wall"] for x in entries),
        "s, wait",
        sum(x["wait"] for x in entries),
        "s",
    )


if __name__ == "__main__":
    parity()
    ledger()
