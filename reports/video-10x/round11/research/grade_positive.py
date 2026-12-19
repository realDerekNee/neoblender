"""Apply the unchanged R11 per-film gates, with the old ship ROI as a separate diagnostic."""

from pathlib import Path
import sys
from statistics import mean

here = Path(__file__).resolve().parent
p = here.parent
sys.path.insert(0, str(p))
import grade11 as a  # noqa: E402

g = a.g
dev = ("flacon", "ship")


def ship_crop(verify):
    from ship import roi

    refs = a.q.reference_reader("ship", True)
    rows = []
    clips = ["ship-64", "ship"]
    if (p / "ship-proposal.mp4").exists():
        clips.append("ship-proposal")
    for i, images in enumerate(zip(*(g.frames(p / f"{k}.mp4") for k in clips), strict=True)):
        if i not in (16, 201):
            continue
        t = g.assess6.luma(refs[i].astype("f"))[roi]
        row = {"frame": i}
        for k, im in zip(clips, images, strict=True):
            y = g.assess6.luma(im.astype("f"))[roi]
            row[k] = float(g.avg(abs(y - t)))
        rows.append(row)
    assert len(rows) == 2
    rows.append({"frame": "avg", **{k: mean(x[k] for x in rows) for k in clips}})
    g.store("ship-metal.csv", rows, verify)
    print(rows, flush=True)


def collect(verify):
    sys.path.insert(0, str(p / "review"))
    import audit
    import events

    intervals = [a.read(k + "-lock") for k in (*a.keys, *dev)]
    intervals.extend(a.read(k)["meter"] for k in ("pilot-washer", "pilot-flacon", "calibration"))
    intervals.extend(a.read("research/" + name)["meter"] for name in ("probes", "density"))
    intervals.sort(key=lambda item: item["begin"])
    for m in intervals:
        a.q.check_lock(m)
    assert len(intervals) == 10 and all(x["end"] <= y["begin"] for x, y in zip(intervals, intervals[1:]))
    g.store("research/all-locks.csv", intervals, verify)
    checks = a.read("research/probes")["cases"]
    rows = []
    for k in dev:
        out = a.read(k)
        assert not checks[k]["veto"]
        t = checks[k]["decision_s"]
        f = out["proposal"]["groups"][5]["frames"][11]
        assert f["frame"] == 111
        old = checks[k]["variants"]["standard"]["hash"]
        decision = out.get("witness", {})
        print(k, "program", out["route"], "early hash", old == f["sha"], "reasons", out["veto"])
        for tag in (k, k + "-proposal"):
            if not (p / f"{tag}-result.csv").exists():
                continue
            result = a.audit(tag)
            scores = audit.quality(tag)
            accepted = result["continuous"] and all(scores[s + "_pass"] for s in ("gate", "main", "extra"))
            assert (a.q.table(p / f"{tag}-result.csv")[0]["accepted"] == "True") == accepted
            rows.append(
                dict(
                    **result,
                    accepted=accepted,
                    preflight_s=t,
                    incl_early_x=result["base"] / (result["wall"] + t),
                    incl_early_both_x=result["base_wall"] / (result["wall"] + t),
                    same_raw111=old == f["sha"],
                    same_judge=decision.get("independent_sha") == checks[k]["witness"]["independent_sha"],
                    same_native=decision.get("stock_sha") == checks[k]["witness"]["stock_sha"],
                    proposal_s=out["proposal_s"],
                    check_s=out["decision_s"] - out["proposal_s"],
                    paths_s=sum(t["seconds"] for x in out["attempts"] for t in x["ticks"]),
                    **scores,
                )
            )
    g.store("research/development.csv", rows, verify)
    if not verify:
        events.keys = dev

        def write(name, rows):
            if rows:
                audit.write("research/" + name, rows)
            else:
                print(name, "empty")

        events.write = write
        events.scan()


if __name__ == "__main__":
    verify = "--verify" in sys.argv
    if "--collect" in sys.argv:
        collect(verify)
    else:
        a.keys = tuple(k for k in dev if k in sys.argv) or dev
        a.execute(verify)
        if "ship" in a.keys:
            ship_crop(verify)
