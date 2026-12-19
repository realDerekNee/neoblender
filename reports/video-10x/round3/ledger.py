"""Create machine-readable delivery accounts. No candidate borrows another one's setup."""

import json

import numpy as np

from deliver import sha, out, tmp, old
from measure import csvout, movie
from base import series


def original(sc):
    if sc == "duo":
        ok = json.loads((tmp / "duo-fine64.json").read_text())
        total = json.loads((tmp / "original-wall.jsonl").read_text().splitlines()[0])["seconds"]
        return ok["process_s"], total
    good = json.loads((old / f"{sc}-fine64.json").read_text())
    failed = sum(
        row["process_s"]
        for row in lines(old / "timing.jsonl")
        if row["scene"] == sc and row["key"].startswith("fine64-") and row["key"] not in good["chunks"]
    )
    return good["process_s"], good["process_s"] + failed


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def ledger():
    deliveries = []
    attempts = []
    for result in sorted(tmp.glob("*/result.json")):
        folder = result.parent
        name = folder.name
        obj = json.loads(result.read_text())
        sc = obj["scene"]
        orig, total = original(sc)
        assert sha(movie(sc, name)) == obj["sha256"]
        obs = lines(folder / "trials.jsonl")
        segments = [s.split("'")[1] for s in (folder / "parts.txt").read_text().splitlines()]
        used = [r for r in obs if r["file"] in segments]
        assert sum(r["count"] for r in used) == 240
        assert len(segments) == len(used)
        assert sorted(r["frame"] for r in used) == list(range(0, 240, obj["block"]))
        data = {
            k: obj[k]
            for k in [
                "scene",
                "wall",
                "render",
                "retries",
                "failed",
                "hits",
                "patch",
                "area",
                "replay",
                "extent",
                "block",
                "spp",
                "sha256",
            ]
        }
        # Deduplicate committed artifacts. A rejected replay may itself
        # have been the one that built all the views.
        data.update(
            method=name,
            original_ok=orig,
            original_total=total,
            ratio=total / obj["wall"],
            ratio_vs_clean=orig / obj["wall"],
            stored=int(obj["params"][""]) * 240 // obj["extent"],
            rechecks=sum(r.get("retraced", 0) for r in obs),
            params=json.dumps(obj["params"], sort_keys=True),
        )
        deliveries.append(data)
        for r in obs:
            kept = r["file"] in segments
            attempts.append(
                dict(
                    method=name,
                    part=r["file"],
                    frame=r["frame"],
                    count=r["count"],
                    accepted=kept,
                    exit=r["exit"],
                    clock=r["including_check"],
                    process=r["seconds"],
                    saved=r["saved"],
                    reused=r.get("reused"),
                    retraced=r.get("retraced"),
                    replaced=r.get("replaced"),
                    note=r["message"] or ("" if kept else "rejected by validation or superseded"),
                    sha256=r.get("sha256", ""),
                    content=r["content"],
                )
            )
    csvout(out / "deliveries.csv", deliveries)
    csvout(out / "attempts.csv", attempts)
    csvout(
        out / "references.csv",
        [
            dict(scene=s, frame=i, sha256=sha((tmp if s == "duo" else old) / f"{s}-ref256/{i:03}.png"))
            for s in ["classroom", "monster", "duo"]
            for f in (series.pairs + ([] if s == "classroom" else series.holdout))
            for i in [f, f + 1]
        ],
    )
    base = [
        dict(scene=s, success=original(s)[0], wall=original(s)[1], sha256=sha(movie(s, "base")))
        for s in ["classroom", "monster", "duo"]
    ]
    csvout(out / "stock.csv", base)
    (out / "duo-stock.jsonl").write_bytes((tmp / "timing.jsonl").read_bytes())
    for name in ["plane", "receiver"]:
        rows = []
        for f in (tmp / name).glob("probe-*.json"):
            rows.extend(json.loads(f.read_text()))
        if not rows:
            continue
        rows.sort(key=lambda v: (v["frame"], v["method"]))
        for r in rows:
            r["settings"] = json.dumps(r["settings"], sort_keys=True)
        csvout(out / (name + "-probe.csv"), rows)
        for k in sorted(set(x["method"] for x in rows)):
            print(name, k, np.mean([x["psnr"] for x in rows if x["method"] == k]))


if __name__ == "__main__":
    ledger()
