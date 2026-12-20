"""Symmetric convergence first. Never turn a failed or partial screen into a speed ratio."""

from session8 import base, scenes
from quality8 import fields, readings, assess
from references import frames
from evidence import table, load
from collections import defaultdict
from statistics import median
from pathlib import Path
import json, sys, csv, shutil


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    groups = defaultdict(dict)
    all_rows = []
    native_costs = []
    for n, i, engine, preset, p, seconds, png, first in readings(base):
        if i not in frames:
            continue
        raw = assess(n, i, p)
        if engine == "neo":
            entry = next(x for x in load(p.parent / "cost.jsonl") if x["name"] == p.stem)
            native_costs.append(dict(path=str(p), scene=n, setting=preset, frame=i, **entry))
            cap = entry["spp"]
            minimum = entry.get("minimum", cap)
            actual = entry.get("effective", cap)
            denoise = entry["denoise"] / 1000
            source = (p.parents[2] / "source").read_text()
            threshold = ""
        else:
            cap, threshold = map(int, preset.split("-"))
            threshold /= 10000
            minimum = 8
            actual = denoise = ""
            source = "Blender 5.3 Cycles"
        row = dict(
            scene=n,
            frame=i,
            engine=engine,
            setting=preset,
            cap=cap,
            minimum=minimum,
            threshold=threshold,
            effective=actual,
            time_s=seconds,
            denoise_s=denoise,
            through_png_s=png,
            first=first,
            path=p,
            version=source,
            **raw
        )
        group = groups[n, engine, preset]
        assert i not in group and seconds > 0 and png >= seconds
        group[i] = row
        all_rows.append(row)
    table(out / "scores.csv", all_rows)
    (out / "native.jsonl").write_text("".join(json.dumps(r) + "\n" for r in native_costs))
    summary = []
    for (n, engine, preset), group in sorted(groups.items()):
        row = next(iter(group.values()))
        fail = [i for i in frames if i in group and not group[i]["numeric"]]
        missing = [i for i in frames if i not in group]
        glints = [g for g in group.values() if g["glints"] != ""]

        def add(k):
            return sum(g[k] for g in group.values())

        summary.append(
            dict(
                scene=n,
                engine=engine,
                setting=preset,
                cap=row["cap"],
                minimum=row["minimum"],
                threshold=row["threshold"],
                tested=len(group),
                numeric=len(group) - len(fail),
                passed=not fail and not missing,
                failed_frames=" ".join(map(str, fail)),
                missing_frames=" ".join(map(str, missing)),
                time_s=add("time_s"),
                through_png_s=add("through_png_s"),
                starts=add("first"),
                glint_frames=len(glints),
                glints=sum(g["glints"] for g in glints) if glints else "",
                ref_glints=sum(g["ref_glints"] for g in glints) if glints else "",
                matches=sum(g["matches"] for g in glints) if glints else "",
                repeated=sum(g["repeatable"] for g in glints) if glints else "",
                repeated_matches=sum(g["repeat_matches"] for g in glints) if glints else "",
                **{"worst_" + k: min(g["margin_" + k] for g in group.values()) for k in fields}
            )
        )
    table(out / "tiers.csv", summary)
    rows = []
    for n in scenes:

        def candidates(engine):
            return sorted(
                [x for x in summary if x["scene"] == n and x["engine"] == engine and x["passed"]],
                key=lambda x: x["time_s"],
            )

        for cy in candidates("cycles"):
            for neo in candidates("neo"):
                a, b = [groups[n, x["engine"], x["setting"]] for x in (cy, neo)]
                meet = [i for i in frames if all(a[i][k] >= b[i][k] for k in fields)]
                warm = [i for i in frames if not a[i]["first"] and not b[i]["first"]]
                speed = [a[i]["time_s"] / b[i]["time_s"] for i in frames]
                rows.append(
                    dict(
                        scene=n,
                        cycles=cy["setting"],
                        neo=neo["setting"],
                        samples=len(a),
                        cycles_s=cy["time_s"],
                        neo_s=neo["time_s"],
                        numeric_ratio=cy["time_s"] / neo["time_s"],
                        through_png_ratio=cy["through_png_s"] / neo["through_png_s"],
                        cycles_above_neo_all_metrics=len(meet),
                        neo_above_cycles_all_metrics=sum(
                            all(b[i][k] >= a[i][k] for k in fields) for i in frames
                        ),
                        both_warm=len(warm),
                        warm_only_ratio=(
                            sum(a[i]["time_s"] for i in warm) / sum(b[i]["time_s"] for i in warm)
                            if warm
                            else ""
                        ),
                        min_frame_ratio=min(speed),
                        median_frame_ratio=median(speed),
                        max_frame_ratio=max(speed),
                        cycle_batches=cy["starts"],
                        neo_batches=neo["starts"],
                        blind_approved=False,
                    )
                )
    if rows:
        table(out / "cost-ratios.csv", rows)
    for f in [base / "glint-crops/peaks.csv", base / "ladder/raw.jsonl", base / "slots.log"]:
        if f.exists():
            shutil.copyfile(f, out / f.name)
    for x in summary:
        print(
            x["scene"],
            x["engine"],
            x["setting"],
            x["numeric"],
            "/",
            x["tested"],
            round(x["time_s"], 3),
            x["failed_frames"],
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
