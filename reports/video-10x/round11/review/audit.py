"""Offline timing, decision and provenance tables. Requires archived raw-source receipts, not the GPU."""

from pathlib import Path
import csv
import sys
from statistics import mean
from hashlib import sha256

p = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(p))
from grade11 import read, keys, q  # noqa: E402


def write(name, rows):
    with (p / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stored(k, suffix):
    return q.table(p / f"{k}-{suffix}.csv")


def quality(k):
    a = stored(k, "quality")
    result = {}
    for group in ["main", "extra", "gate"]:
        rows = [z for z in a if z["group"] == group]
        assert [v["method"] for v in rows] == ["base", "new"]
        result[group + "_pass"] = rows[1]["passed"] == "True"
        for metric in ["psnr", "ssim", "mae", "tmae"] if group != "gate" else ["roi"]:
            aa, bb = [float(z[metric]) for z in rows]
            result.update(
                {
                    group + "_" + metric + "_base": aa,
                    group + "_" + metric: bb,
                    group + "_" + metric + "_delta": bb - aa,
                }
            )
    return result


def receipts(k, auto):
    z = read(k if auto else k + "-64")
    for side in ["proposal", "native"]:
        if side not in z:
            continue
        f = z[side]
        for job in f["stock_jobs"]:
            if not job["code"]:
                assert job["result"]["spp"] == 64 and job["result"]["frames"] == job["count"]
        full = sum([g["frames"] for g in f["groups"]], [])
        assert len(full) == 240 and len(f["checks"]["changes"]) == 239
        yield (
            side if auto else "control",
            dict(
                same_adjacent=len(f["raw_repeats"]),
                same_preview=len(f["preview_repeats"]),
                unique=len(set(y["sha"] for y in full)),
                min_change=min(f["checks"]["changes"]),
                median_change=f["checks"]["median"],
                max_change=max(f["checks"]["changes"]),
                max_bright=max(f["checks"]["bright"]),
                max_border=max(f["checks"]["borders"]),
                flags="|".join(f["checks"]["veto"]),
            ),
        )


def audit():
    tables = []
    groups = []
    shots = []
    locks = []
    for k in keys:
        base, auto, m, ref = (read(k + suffix) for suffix in ["-64", "", "-lock", "-ref256"])
        q.check_lock(m)
        locks.append(m)
        assert auto["auto"] and not base["auto"]
        assert all(x["spp"] == 256 for x in ref["jobs"])
        assert len(ref["hashes"]) == 20
        assert all(job["first"] != 111 for job in ref["jobs"])
        assert auto["route"] == ("stock" if auto["veto"] else "ring")
        if "witness" in auto:
            assert auto["witness"]["frame"] == 111 and auto["witness_jobs"][0]["spp"] == 64
            assert auto["witness_jobs"][-1]["result"]["spp"] == 128
        for case in (False, True):
            for name, row in receipts(k, case):
                groups.append(dict(scene=k, source=name, **row))
        attempts = auto["attempts"]
        report = [z for j in attempts for z in j["report"]]
        ticks = [t for j in attempts for t in j["ticks"]]
        if report:
            success = report[-1]
            assert [x["frame"] for x in success["outputs"]] == list(range(attempts[-1]["first"], 240))
            assert success["radius"] == 16
            assert success["motion"] == success["compensated"]
        paths = [b[3] for x in report for b in x["bins"]]
        resolve = [f for x in report for f in x["outputs"]]
        base_time = base["wall"] - base["discount"]
        witness = auto.get("witness", {})
        shots.append(
            dict(
                scene=k,
                selected=auto["route"],
                reasons="|".join(auto["veto"]),
                check64=witness.get("native", {}).get("psnr"),
                checkProposal=witness.get("paths", {}).get("psnr"),
                max_tile_excess=witness.get("max_tile_excess"),
                roi_excess=witness.get("roi_excess"),
                motion=any(x["compensated"] for x in report),
                path_slots=len(ticks),
                ok_slots=sum(bool(t["ok"]) for t in ticks),
                aggregate_log_outputs=len(resolve),
                repeated_slots=sum(bool(t["ok"]) for t in ticks)
                - len({t["frame"] for t in ticks if t["ok"]}),
                failed_slot_s=sum(t["seconds"] for t in ticks if not t["ok"]),
                repeat_slot_s=sum(
                    t["seconds"]
                    for j, job in enumerate(attempts)
                    for t in job["ticks"]
                    if j > 0
                    and t["ok"]
                    and t["frame"]
                    in {x["frame"] for earlier in attempts[:j] for x in earlier["ticks"] if x["ok"]}
                ),
                peak_packet_GB=max([x["packet_bytes"] for x in report] or [0]) / 1e9,
                fresh_paths_per_pixel=mean(paths) / 1920 / 1080 if paths else None,
                path_s=sum(x["seconds"] for x in ticks),
                including_visibility_s=sum(sum(x["visibility_seconds"]) for x in report),
                output_s=sum(x["total"] for x in resolve),
                including_resolve_s=sum(x["resolve"] for x in resolve),
                render_s=auto["proposal_s"],
                encode_scan_s=auto.get("encode_check_s"),
                witness_s=auto.get("audit_s"),
                decision_s=auto["decision_s"],
                stock_redo_s=auto.get("stock_s", 0),
                cost_s=auto["wall"],
                base_s=base_time,
                target_s=base_time / 10,
                speed_delivered=base_time / auto["wall"],
                speed_diagnostic=base_time / auto["decision_s"],
                speed_optimistic=base_time / (auto["proposal_s"] + auto.get("encode_check_s", 0)),
                control_failed=sum(bool(j["code"]) for j in base["native"]["stock_jobs"]),
                lock_wait_s=m["wait"],
                ref_s=ref["wall"],
            )
        )
        for kind in [k, k + "-proposal"]:
            if not (p / (kind + "-result.csv")).exists():
                continue
            (v,) = stored(kind, "result")
            metrics = quality(kind)
            assert (v["accepted"] == "True") == all(
                [metrics[x + "_pass"] for x in ["main", "extra", "gate"]] + [v["continuous"] == "True"]
            )
            assert len(stored(kind, "movement")) == 239
            tables.append(dict(**v, **metrics))
    for m in [read("pilot-washer")["meter"], read("pilot-flacon")["meter"], read("calibration")["meter"]]:
        q.check_lock(m)
        locks.append(m)
    locks.sort(key=lambda m: m["begin"])
    assert all(a["end"] <= b["begin"] for a, b in zip(locks, locks[1:]))
    for f, h in read("freeze")["source"].items():
        assert sha256((p / f).read_bytes()).hexdigest() == h
    write("locks.csv", locks)
    write("costs.csv", shots)
    write("quality.csv", tables)
    write("continuity.csv", groups)
    print("Confirmed", len(tables), "pairs,", len(locks), "lock intervals.")
    for row in tables:
        print(
            row["scene"],
            row["route"],
            row["accepted"],
            *(
                round(float(row[k]), 6)
                for k in [
                    "speed",
                    "both",
                    "main_psnr_delta",
                    "main_ssim_delta",
                    "extra_psnr_delta",
                    "gate_roi_delta",
                ]
            ),
            flush=True,
        )


if __name__ == "__main__":
    audit()
