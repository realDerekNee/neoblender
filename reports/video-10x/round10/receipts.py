"""Audit every selection against frozen thresholds. No scene, renderer or repository checkout needed."""

import csv
import sys
from bench import p, read
from guard import veto


def rows(key):
    ticket = read(p / (key + ".json"))
    base = read(p / (key + "-64.json"))
    coverage = ticket["survey"]
    groups = ticket["groups"]
    audited = []
    for native, group, lock in zip(base["groups"], groups, ticket["locks"][1:-1], strict=True):
        i = group["first"]
        geom = coverage["result"]["frames"][i : i + 20]
        reasons = veto(coverage, i)

        def peak(field):
            return max(x[field] for x in geom)

        def worst(field):
            return max((entry[field] for entry in group.get("check", [])), default=None)

        if not reasons and audited[-2:] == [True, True]:
            reasons = ["circuit_breaker"]
        if not reasons:
            if "ring" not in group:
                assert "probe" in group
                reasons = ["probe_failed"]
            elif not group["ring"]["valid"]:
                reasons = ["path_failed"]
            else:
                assert len(group["check"]) == 20
                if worst("line") > 0.03:
                    reasons.append("border_loss")
                if worst("patch") > 32 or worst("bias") > 5:
                    reasons.append("tile_bias")
                if "repeated_path_frame" in group["veto"]:
                    reasons.append("repeated_path_frame")
                if not reasons:
                    if "sentinel" not in group:
                        assert "challenge" in group
                        reasons = ["challenge_failed"]
                    else:
                        assert group["challenge"]["result"]["spp"] == 128
                        check = group["sentinel"]
                        a, b = check["native"], check["paths"]
                        if (
                            b["psnr"] < a["psnr"] - 0.20
                            or b["ssim"] < a["ssim"] - 0.0015
                            or b["mae"] > a["mae"] * 1.10 + 0.04
                        ):
                            reasons.append("sentinel_error")
                        if check["max_tile_excess"] > 3 or check["max_edge_excess"] > 1.5:
                            reasons.append("local_error")
            audited.append(bool(reasons))
        else:
            assert "probe" not in group
        assert reasons == group["veto"] and (group["route"] == "stock") == bool(reasons)
        assert lock["task"] == key + f"-{i:03}"
        comparison = [s for s in group["stock"] if s["file"].startswith("sentinel-")]
        cost = sum(group.get(k, {}).get("seconds", 0) for k in ("ring", "probe", "challenge")) + sum(
            x["seconds"] for x in comparison
        )
        equal = sum(
            x["sha"] == y["sha"]
            for x, y in zip(native["encoded"]["frames"], group["encoded"]["frames"], strict=True)
        )
        yield dict(
            scene=key,
            first=i,
            route=group["route"],
            veto="|".join(reasons),
            edge=peak("edge"),
            missing=peak("missing"),
            near=peak("near"),
            largest=peak("largest"),
            glossy=peak("glossy"),
            sharp=peak("sharp"),
            patch=worst("patch"),
            line=worst("line"),
            bias=worst("bias"),
            trial_s=cost,
            discarded_s=cost if reasons else 0,
            group_s=lock["wall"],
            raw_identical=equal,
            same_h264=native["encoded"]["sha"] == group["encoded"]["sha"],
        )


def check_fault():
    data = read(p / "recovery.json")
    for name, slots in [("clean", 40), ("restart", 61), ("slot", 41)]:
        m = data[name]
        assert m["slots"] == slots and m["sha"] == data["clean"]["sha"] and len(m["sha"]) == 20
        assert m["binary"] == read(p / "freeze.json")["binary"]
    (event,) = data["slot"]["jobs"][0]["recovered"]
    assert (event["frame"], event["output"]) == (80, 70)


if __name__ == "__main__":
    check_fault()
    batch = []
    for key in ("grove", "flacon", "carom", "pavilion", "traffic", "washer"):
        records = list(rows(key))
        batch.extend(records)
        print(
            key,
            "matches",
            sum(x["raw_identical"] for x in records),
            "discarded",
            round(sum(x["discarded_s"] for x in records), 3),
        )
    path = p / "decisions.csv"
    if "--verify" in sys.argv:
        with path.open() as f:
            for expected, actual in zip(batch, csv.DictReader(f), strict=True):
                assert {k: "" if v is None else str(v) for k, v in expected.items()} == actual
    else:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(batch[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(batch)
