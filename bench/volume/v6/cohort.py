"""Score the original frozen timings separately from the new 39-frame capture.

Use V5's identical metric, dual direction test and input checks. Cache only
finished frames. Never infer a time or silently fall back to another build.
"""

from pathlib import Path
import json, sys
from references import names, frames, base, root, key
from sequence_report import digest, compare
from evidence import table, load


def collect(out, tag):
    out.mkdir(exist_ok=True, parents=True)
    folder = "edition" if tag == "R5" else "../vol6/" + tag
    cache = base / folder / "measurements"
    cache.mkdir(exist_ok=True, parents=True)
    all_rows = {}
    for n in names:
        for f in frames:
            ref = root / "hero" / key(n, f)
            image = base / folder / n / f"{f-1:03d}.png"
            if not (ref / "holdout.png").exists() or not image.is_file():
                continue
            ledger = image.parent / "cost.jsonl"
            if not ledger.exists() or f - 1 not in {int(r["name"]) for r in load(ledger)}:
                continue
            data = cache / f"{n}-{f}.json"
            if not data.exists():
                record = compare(out, n, f, folder)
                data.with_suffix(".tmp").write_text(json.dumps(record, indent=1) + "\n")
                data.with_suffix(".tmp").replace(data)
                print(n, f, tag, record["timing"][0]["both"], flush=True)
            result = json.loads(data.read_text())
            (rec,) = result["timing"]
            assert rec["reference_sha"] == digest(ref / "reference-2048.png")
            assert rec["native_sha"] == digest(image)
            assert rec["source_sha"] == digest(image.with_suffix(".nb"))
            assert result["batches"] == [dict(scene=n, frame=f, **r) for r in load(ref / "timings.jsonl")]
            rec.pop("prev_s")
            rec.pop("prev_first")
            result["quality"] = [r for r in result["quality"] if r["version"] == "R5"]
            result["quality"][0]["version"] = "R5" if tag == "R5" else "R6"
            for k, rows in result.items():
                all_rows.setdefault(k, []).extend(rows)
    if not all_rows:
        return
    for k, rows in all_rows.items():
        table(out / (k + ".csv"), rows)
    totals = []
    for n in names:
        timed = [r for r in all_rows["timing"] if r["scene"] == n]
        if not timed:
            continue
        q = [r for r in all_rows["quality"] if r["scene"] == n]
        h = [r for r in all_rows["halves"] if r["scene"] == n]
        count = len(timed)
        assert len(h) == 2 * len(q) == 2 * count
        sums = {
            k: sum(a[k] for a in timed)
            for k in (
                "native_s",
                "trace_s",
                "oidn_s",
                "cycles2048_s",
                "faster_half_s",
                "first",
                "both",
                "screen_10",
            )
        }
        row = dict(
            scene=n,
            frames=count,
            **sums,
            speed2048=sums["cycles2048_s"] / sums["native_s"],
            speed_half=sums["faster_half_s"] / sums["native_s"],
            min2048=min(r["speed2048"] for r in timed),
            min_half=min(r["speed_half"] for r in timed),
            peak=max(abs(r["worst"]) for r in q),
            **{
                k: sum(a[k] for a in q) / count
                for k in ("mae", "psnr", "ssim", "detail", "p99_tile", "outliers", "over10")
            },
            **{f"min_margin_{k}": min(a[k] - a["other_" + k] for a in h) for k in ("psnr", "ssim", "detail")},
        )
        totals.append(row)
        print(
            tag,
            n,
            count,
            sums["both"],
            sums["screen_10"],
            *[round(row[k], 3) for k in ("speed2048", "speed_half", "min_half", "mae", "peak")],
        )
    table(out / "summary.csv", totals)
    if tag != "R5" and sum(q["frames"] for q in totals) == 39:
        process = []
        for row in totals:
            n = row["scene"]
            groups = load(base / folder / n / "process.jsonl")
            costs = load(base / folder / n / "cost.jsonl")
            assert [i for g in groups for i in g["frames"]] == list(frames)
            for group in groups:
                data = [a for a in costs if int(a["name"]) + 1 in group["frames"]]
                assert sum(r["png"] for r in data) / 1000 <= group["seconds"]
                process.append(
                    dict(
                        scene=n,
                        frames=" ".join(map(str, group["frames"])),
                        seconds=group["seconds"],
                        render_s=sum(r["total"] for r in data) / 1000,
                        through_png_s=sum(r["png"] for r in data) / 1000,
                    )
                )
        table(out / "process.csv", process)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for tag in sys.argv[2:]:
        collect(out / "frozen" if tag == "R5" else out, tag)
