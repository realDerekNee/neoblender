"""Same inputs, raw fixed Cycles references and all measured native costs.
No unmeasured times and no extrapolation. Compare each side against the
other independently, retaining both results, plus signed 12px residuals.
"""

from edition import current as output_folder
from pathlib import Path
import hashlib, json, sys
import numpy as np
from references import root, base, names, frames, key
from variants import film
from evidence import score, load, table
from audit import accepted, blocks, rgb
from compare import times
from lease import canonical
from formats import counts, glass

studies = ("crescent", "lantern", "kite", "rose_feet")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare(out, n, f, current):
    k = key(n, f)
    d = root / "hero" / k
    prev = film / n / f"{f-1:03d}.png"
    native = base / current / n / prev.name
    src = native.with_suffix(".nb")
    assert src.read_bytes() == prev.with_suffix(".nb").read_bytes()
    assert canonical(src) == canonical(d / (k + ".nb"))
    ref = d / "reference-2048.png"
    a, b = d / "reference-1024.png", d / "holdout.png"
    runs = times(d, 2048)
    assert len(runs) == 8 and [r["i"] for r in runs] == list(range(8))
    net = [sum(r["net"] for r in half) for half in (runs[:4], runs[4:])]

    def cost(p):
        costs = load(p)
        rows = [r for r in costs if int(r["name"]) == f - 1]
        assert len(rows) == 1
        return rows[0]

    prevrow = cost(prev.parent / "cost.jsonl")
    row = cost(native.parent / "cost.jsonl")
    assert row["spp"] == counts.get(n, glass)
    if n == "phone":
        assert row["minimum"] == 80
    else:
        assert "minimum" not in row
    duration = row["total"] / 1000
    record = dict(
        scene=n,
        frame=f,
        first=row["first"],
        native_s=duration,
        trace_s=row["trace"] / 1000,
        oidn_s=row["denoise"] / 1000,
        prep_s=row["prep"] / 1000,
        prev_s=prevrow["total"] / 1000,
        prev_first=prevrow["first"],
        spp=row["spp"],
        effective=row.get("effective", row["spp"]),
        cycles2048_s=sum(net),
        cycles_a_s=net[0],
        cycles_b_s=net[1],
        faster_half_s=min(net),
        speed2048=sum(net) / duration,
        speed_half=min(net) / duration,
        cycles_gross_s=sum(r["seconds"] for r in runs),
        source_sha=digest(src),
        reference_source_sha=digest(d / (k + ".nb")),
        ir_sha=digest(d / "scene.json"),
        reference_sha=digest(ref),
        native_sha=digest(native),
    )
    comparisons = []
    for label, x, y in [("A", a, b), ("B", b, a)]:
        candidate = score(native, x)
        other = score(y, x)
        ok = accepted(candidate, other)
        comparisons.append(
            dict(
                scene=n,
                frame=f,
                target=label,
                passed=ok,
                **candidate,
                **{"other_" + q: v for q, v in other.items()},
            )
        )
    record["both"] = all(j["passed"] for j in comparisons)
    record["screen_10"] = record["both"] and record["speed_half"] >= 10
    diffs = []
    for label, p in [("R4", prev), ("R5", native)]:
        delta = rgb(p) - rgb(ref)
        m = score(p, ref)
        m["outliers"] = int((abs(delta).max(2) > 24).sum())
        err = blocks(delta)
        iy, ix, ch = np.unravel_index(abs(err).argmax(), err.shape)
        diffs.append(
            dict(
                scene=n,
                frame=f,
                version=label,
                **m,
                worst=err[iy, ix, ch].item(),
                x=int(ix * 12),
                y=int(iy * 12),
                channel="RGB"[ch],
                over10=int((abs(err).max(2) > 10).sum()),
                p99_tile=float(np.percentile(abs(err).max(2), 99)),
            )
        )
    return dict(
        timing=[record],
        halves=comparisons,
        quality=diffs,
        batches=[dict(scene=n, frame=f, **r) for r in runs],
    )


def report(out, scenes, current, partial=False):
    cache = base / current / "measurements"
    cache.mkdir(exist_ok=True, parents=True)
    all_rows = {}
    for n in scenes:
        for f in (frames if n in names else (36,)):
            d = root / "hero" / key(n, f)
            if partial and (
                not (d / "holdout.png").exists() or not (base / current / n / f"{f-1:03d}.png").exists()
            ):
                continue
            file = cache / f"{n}-{f}.json"
            if file.exists():
                row = json.loads(file.read_text())
                rec = row["timing"][0]
                assert rec["reference_sha"] == digest(d / "reference-2048.png")
                assert rec["native_sha"] == digest(base / current / n / f"{f-1:03d}.png")
            else:
                row = compare(out, n, f, current)
                print(n, f, row["timing"][0]["both"], round(row["timing"][0]["speed_half"], 3), flush=True)
                file.write_text(json.dumps(row, indent=1) + "\n")
            for k, values in row.items():
                all_rows.setdefault(k, []).extend(values)
    if not all_rows:
        return
    for k, rows in all_rows.items():
        table(out / (k + ".csv"), rows)
    totals = []
    for n in scenes:
        timed = [x for x in all_rows["timing"] if x["scene"] == n]
        if not timed:
            continue
        q = [x for x in all_rows["quality"] if x["scene"] == n]
        count = len(timed)
        sums = {
            k: sum(a[k] for a in timed)
            for k in (
                "native_s",
                "trace_s",
                "oidn_s",
                "prev_s",
                "cycles2048_s",
                "faster_half_s",
                "both",
                "screen_10",
            )
        }
        warm = [x for x in timed if not x["first"] and not x["prev_first"]]
        row = dict(
            scene=n,
            frames=count,
            **sums,
            warm_pairs=len(warm),
            speed2048=sums["cycles2048_s"] / sums["native_s"],
            speed_half=sums["faster_half_s"] / sums["native_s"],
            min2048=min(x["speed2048"] for x in timed),
            min_half=min(x["speed_half"] for x in timed),
            warm_change=(
                (sum(x["native_s"] for x in warm) / sum(x["prev_s"] for x in warm) - 1) * 100
                if warm
                else None
            ),
        )
        for v in ("R4", "R5"):
            r = [a for a in q if a["version"] == v]
            for k in ("mae", "detail", "psnr", "ssim", "outliers", "p99_tile", "over10"):
                row[v + "_" + k] = sum(a[k] for a in r) / len(r)
            row[v + "_peak"] = max(abs(x["worst"]) for x in r)
        totals.append(row)
        print(
            n,
            count,
            sums["both"],
            sums["screen_10"],
            *[
                round(row[i], 3)
                for i in ("speed2048", "speed_half", "min_half", "R4_mae", "R5_mae", "R4_peak", "R5_peak")
            ],
        )
    table(out / "summary.csv", totals)


if __name__ == "__main__":
    report(Path(sys.argv[1]), names + studies, output_folder, "partial" in sys.argv)
