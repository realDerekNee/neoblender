"""One row per measured render. Never infer an unmeasured frame, setting or crossover."""

import sys, json, csv
from pathlib import Path
from collections import defaultdict
from references import root, names, frames, key
from evidence import table, load
from score import metrics, pixels
from slot import base
from measure import measured, digest
from coverage import fields, cost, ours
from ladder import data


def valid(a, b):
    return all(a[f] >= b[f] for f in fields)


def half(n, i, p, target):
    d = root / "hero" / key(n, i)
    a, b = d / "reference-1024.png", d / "holdout.png"
    if target == "B":
        a, b = b, a
    tag = digest(p) + "-" + digest(b) + "-" + digest(a)
    cache = base / "scores" / ("pair-" + tag + ".json")
    if not cache.exists():
        ref = pixels(a)
        other = metrics(pixels(b), ref)
        own = metrics(pixels(p), ref)
        rec = dict(
            scene=n,
            frame=i,
            target=target,
            passed=valid(own, other),
            **own,
            **{"other_" + k: v for k, v in other.items()}
        )
        cache.write_text(json.dumps(rec))
    return json.loads(cache.read_text())


def report(tag, out, with_halves=False):
    out.mkdir(parents=True, exist_ok=True)
    obs = {}
    rows = []
    pairs = []
    for n in names:
        for i in frames:
            src = ours(n, i, tag)
            if not (src.exists() and (root / "hero" / key(n, i) / "reference-2048.png").exists()):
                continue
            t = cost(n, i, tag)
            q = measured(n, i, src)
            obs[n, i] = q, t
            rows.append(
                dict(
                    scene=n,
                    frame=i,
                    spp=t["spp"],
                    min_spp=t.get("minimum", t["spp"]),
                    active=t.get("refined", 0),
                    middle=t.get("middle", 0),
                    top=t.get("top", 0),
                    effective=t.get("effective", t["spp"]),
                    trace_ms=t["trace"],
                    denoise_ms=t["denoise"],
                    prep_ms=t["prep"],
                    total_ms=t["total"],
                    png_ms=t["png"],
                    first=t["first"],
                    **q
                )
            )
            if with_halves:
                pairs.extend(half(n, i, src, target) for target in "AB")
        if rows:
            table(out / "native.csv", rows)
        if pairs:
            table(out / "halves.csv", pairs)
        ok = {r["frame"] for r in pairs if r["scene"] == n and not r["passed"]}
        print(
            n,
            "compared",
            sum(k == n for k, i in obs),
            "halves failed",
            sorted(ok) if with_halves else "not scored",
            flush=True,
        )
    records = []
    groups = defaultdict(list)
    seen = set()
    for r in data():
        n, i = r["scene"], r["frame"]
        q = int(round(r["threshold"] * 10000))
        keyval = (n, r["max_spp"], q)
        assert (keyval, i) not in seen
        seen.add((keyval, i))
        assert (
            r["quality"] == "HIGH" and r["prefilter"] == "ACCURATE" and r["adaptive"] and r["minimum"] == 8
        )
        if (n, i) not in obs:
            continue
        a, t = obs[n, i]
        b = measured(n, i, r["path"])
        assert a["target_sha"] == b["target_sha"]
        rec = dict(
            **r,
            **b,
            reached=valid(b, a),
            **{k + "_delta": round(b[k] - a[k], 6) for k in fields},
            native_s=t["total"] / 1000,
            native_png_s=t["png"] / 1000
        )
        records.append(rec)
        groups[keyval].append(rec)
    if records:
        table(out / "cycles.csv", records)
    summary = []
    for (n, cap, q), rr in sorted(groups.items(), key=lambda e: (e[0][0], -e[0][2], e[0][1])):
        failures = [r["frame"] for r in rr if not r["reached"]]
        state = "rejected" if failures else ("qualified" if len(rr) == 13 else "incomplete")
        ns = sum(r["native_s"] for r in rr)
        cs = sum(r["render_s"] for r in rr)
        npng = sum(r["native_png_s"] for r in rr)
        cpng = sum(r["png_s"] for r in rr)
        ratio = cs / ns if state == "qualified" else ""
        pngratio = cpng / npng if state == "qualified" else ""
        item = dict(
            scene=n,
            max_spp=cap,
            threshold=q / 10000,
            n=len(rr),
            passed=len(rr) - len(failures),
            failed_frames=" ".join(map(str, sorted(failures))),
            state=state,
            native_s=ns,
            cycles_s=cs,
            native_png_s=npng,
            cycles_png_s=cpng,
            speed=ratio,
            speed_png=pngratio,
            **{"min_" + k: min(r[k + "_delta"] for r in rr) for k in fields}
        )
        summary.append(item)
        print(
            n,
            cap,
            q,
            len(rr) - len(failures),
            "/",
            len(rr),
            state,
            round(ratio, 3) if ratio else "-",
            item["failed_frames"],
            flush=True,
        )
    if summary:
        table(out / "presets.csv", summary)
    return rows, records, summary


if __name__ == "__main__":
    report(sys.argv[1], Path(sys.argv[2]), "--halves" in sys.argv)
