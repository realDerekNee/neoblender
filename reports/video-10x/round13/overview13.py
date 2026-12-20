"""One row per full film. Recompute the gates from their unrounded inputs."""

from collections import Counter
from statistics import mean
import sys
import counts13
from score13 import p, q, r, read
from ledger13 import save


def tables():
    rows = []
    sampling = []
    failed_attempts = []
    n = 1920 * 1080
    for budget in q.table(p / "budgets.csv"):
        name = budget["clip"]
        src = read(p / (name + ".json"))
        jobs = [j for j in src["jobs"] if j["finished"]]
        for j in src["jobs"]:
            if j["finished"] or src["route"] in ("a", "stack"):
                continue
            log = p / f"{name}-F{j['first']:03d}-{j['file']}.txt"
            if "--verify" not in sys.argv and not log.exists():
                raw = r / name / f"{j['first']:03d}" / j["file"]
                log.write_bytes(raw.read_bytes())
            lines = log.read_text().splitlines()
            assert j["code"] != 0 and all(any(s in x for x in lines) for s in j["errors"])
            discarded = counts13.parse(lines)
            cost = sum(row["done"] for row in discarded)
            for row in discarded:
                assert sum(int(ns) * count for ns, count in row["hist"].items()) == row["done"]
            failed_attempts.append(
                dict(
                    clip=name,
                    first=j["first"],
                    log=log.name,
                    seconds=j["seconds"],
                    completed_passes=len(discarded),
                    known_discarded=cost,
                )
            )

        (check,) = q.table(p / (name + "-result.csv"))
        raw = q.table(p / (name + "-quality.csv"))
        samples = {(x["group"], x["method"]): x for x in raw}
        move = q.table(p / (name + "-movement.csv"))
        out = dict(
            clip=name,
            paths=int(budget["pt_paths"]),
            actual_spp=float(check["avg_spp"]),
            path_ratio=float(check["path_ratio"]),
            seconds=float(check["wall"]),
            baseline=float(check["base"]),
            ratio=float(check["speed"]),
            including_interrupt=float(check["both"]),
        )
        fail = []
        for field in ["counts_ok", "continuous"]:
            if check[field] != "True":
                fail.append(field)
        for group in ("main", "extra", "gate"):
            base, test = [samples[group, k] for k in ("base", "new")]
            fields = ("roi",) if group == "gate" else ("psnr", "ssim", "tmae")
            ok = True
            for k in fields:
                b, a = float(base[k]), float(test[k])
                prefix = group + "_" + k
                out[prefix + "_64"] = b
                out[prefix] = a
                out[prefix + "_delta"] = a - b
                if k == "tmae":
                    out[prefix + "_ratio"] = a / b
                if not {"roi": a <= b, "psnr": a >= b - 0.3, "ssim": a >= b - 0.003, "tmae": a <= 1.1 * b}[
                    k
                ]:
                    ok = False
                    fail.append(prefix)
            assert str(ok) == check[group] == test["passed"]
        assert str(not fail) == check["accepted"]
        compared = q.table(p / (name + "-frames.csv"))
        base = {int(x["frame"]): float(x["psnr"]) for x in compared if x["method"] == "base"}
        delta = {
            int(x["frame"]): float(x["psnr"]) - base[int(x["frame"])]
            for x in compared
            if x["method"] == "new"
        }
        assert len(base) == len(delta) == 20
        out.update(
            psnr_better_or_same=sum(v >= 0 for v in delta.values()),
            lowest_psnr_delta=min(delta.values()),
            lowest_delta_frame=min(delta, key=delta.get),
            failed=" ".join(fail),
            accepted=not fail,
            at_least_10x=not fail and out["ratio"] >= 10,
            mean_diff_motion=mean(float(x["delta"]) for x in move),
            group_crossing=mean(float(x["delta"]) for x in move if int(x["frame"]) % 20 == 0),
            group_internal=mean(float(x["delta"]) for x in move if int(x["frame"]) % 20 != 0),
        )
        assert len(move) == 239
        rows.append(out)
        hist = {k: Counter() for k in ("observed", "guide", "repairs")}
        for job in jobs:
            for camera in job.get("counters", []):
                hist[camera["kind"]].update({int(i): count for i, count in camera["hist"].items()})
            for _, used, _, fresh in job.get("local", []):
                hist["observed"].update({fresh: used, 64: n - used})
        keys = sum(j["result"].get("keys", 20) for j in jobs)
        assert n * keys == sum(hist["observed"].values())
        if src["route"].startswith("u"):
            assert hist["observed"] == Counter({src["request"]: 240 * n}) and keys == 240
        for kind, bins in hist.items():
            cost = sum(count * ns for ns, count in bins.items())
            assert cost == int(
                budget[{"observed": "observation", "guide": "guide", "repairs": "repair"}[kind]]
            )
            if bins:
                sampling.append(
                    dict(
                        clip=name,
                        observations=keys,
                        source=kind,
                        path_count=cost,
                        effective_spp=cost / (240 * n),
                        traced_pixels=sum(bins.values()),
                        one_spp_fraction=bins[1] / sum(bins.values()),
                        distribution=" ".join(f"{k}={bins[k]}" for k in sorted(bins)),
                    )
                )
        print(name, round(out["actual_spp"], 3), round(out["ratio"], 3), out["failed"] or "passed")
    save(p / "summary.csv", rows)
    save(p / "distribution.csv", sampling)
    if failed_attempts:
        save(p / "discarded.csv", failed_attempts)


if __name__ == "__main__":
    tables()
