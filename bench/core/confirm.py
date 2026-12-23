"""Predeclared sample counts on fresh seeds and a paired area-light fallback test."""

import csv
import sys
from statistics import median

from run import baseline, bins, job, root
from score import csvout, pixels, quality, records, sheet

folder = root / "round2"
seeds = (37, 95, 151, 227)


def run(repetition=0):
    scenes = ("panels", "lanterns") if repetition == 0 else ("lanterns",)
    for scene in scenes:
        for i, seed in enumerate(seeds):
            first = (i + repetition) % 2
            for core in (first, 1 - first):
                label = f"check_{scene}_{seed}_{core}"
                if repetition:
                    label += f"_rep{repetition}"
                if (folder / (label + ".jsonl")).exists():
                    continue
                panels = scene == "panels"
                counts = "4,16,64" if panels else ("4,6,8,12,16" if core else "32,64")
                job(
                    "round2",
                    label,
                    f"SEED={seed}",
                    f"NB_RENDER_CORE={core}",
                    "NB_CORE_DI=auto",
                    bins / "gpu_bench" if core else baseline,
                    "still",
                    "bench/core/panels.nb" if panels else "target/lanterns.nb",
                    640,
                    360,
                    counts,
                    4,
                    "@/" + label,
                )


def repeat():
    """Repeat both sides in full, including slow first measurements."""
    run(1)
    run(2)
    rows = []
    for seed in seeds:

        def data(core, suffix, seed=seed):
            path = folder / f"check_lanterns_{seed}_{core}{suffix}.jsonl"
            return {r["spp"]: r for r in records(path)}

        old, new = [[data(core, suffix) for suffix in ("", "_rep1", "_rep2")] for core in (0, 1)]
        for budget in new[0]:
            target = 32 if budget <= 8 else 64

            def times(group, k):
                first = pixels(group[0][k]["png"])
                for trial in group:
                    assert trial[k]["device"] == "metal"
                    assert (pixels(trial[k]["png"]) == first).all()
                return [trial[k]["warm_ms"] for trial in group]

            a, b = times(old, target), times(new, budget)
            rows.append(
                {
                    "seed": seed,
                    "base_spp": target,
                    "core_spp": budget,
                    **{f"base_ms_{i + 1}": round(t, 3) for i, t in enumerate(a)},
                    **{f"core_ms_{i + 1}": round(t, 3) for i, t in enumerate(b)},
                    "base_ms": round(median(a), 3),
                    "core_ms": round(median(b), 3),
                    "ratio": round(median(a) / median(b), 4),
                }
            )
    csvout(folder / "repeat.csv", rows)
    with (folder / "cross.csv").open() as f:
        cycles = {int(d["spp"]): d for d in csv.DictReader(f) if d["method"] == "cycles"}
    with (folder / "confirm_lanterns.csv").open() as f:
        measured = {(int(d["seed"]), int(d["core_spp"])): d for d in csv.DictReader(f)}
    vs = []
    for d in rows:
        if d["core_spp"] not in (6, 16):
            continue
        c = cycles[8 if d["core_spp"] == 6 else 16]
        lab = measured[d["seed"], d["core_spp"]]
        deltas = {
            k: round(float(lab[m]) - float(c[k]), 6)
            for k, m in [
                ("neo_db", "core_db"),
                ("neo_ssim", "core_ssim"),
                ("cycles_db", "core_vs_cycles_db"),
                ("cycles_ssim", "core_vs_cycles_ssim"),
            ]
        }
        vs.append(
            {
                "seed": d["seed"],
                "cycles_spp": c["spp"],
                "core_spp": d["core_spp"],
                "cycles_ms": c["ms"],
                "core_ms": d["core_ms"],
                "ratio": round(float(c["ms"]) / d["core_ms"], 4),
                **{"delta_" + k: v for k, v in deltas.items()},
                "pass": int(min(deltas.values()) >= 0),
            }
        )
    csvout(folder / "confirm_cycles.csv", vs)


def score():
    for scene in ("panels", "lanterns"):
        rows = []
        grid = []
        panels = scene == "panels"
        ref = folder / ("panels_ref/panels_2048spp.png" if panels else "ref/lanterns_8192spp.png")
        cycles = folder / "cycles/cycles_2048.png"
        for seed in seeds:
            before, after = [
                {r["spp"]: r for r in records(folder / f"check_{scene}_{seed}_{core}.jsonl")} for core in (0, 1)
            ]
            for trial, b in after.items():
                target = trial if panels else (32 if trial <= 8 else 64)
                a = before[target]
                assert a["device"] == b["device"] == "metal" and a["denoiser"] == b["denoiser"]
                x, y = a["png"], b["png"]
                ta, tb = a["warm_ms"], b["warm_ms"]
                p, s = quality(x, ref)
                q, r = quality(y, ref)
                row = {
                    "seed": seed,
                    "base_spp": target,
                    "core_spp": trial,
                    "base_ms": round(ta, 3),
                    "core_ms": round(tb, 3),
                    "ratio": round(ta / tb, 4),
                    "base_db": p,
                    "core_db": q,
                    "base_ssim": s,
                    "core_ssim": r,
                }
                if panels:
                    delta = abs(pixels(x) - pixels(y))
                    row["changed_pixels"] = int((delta.max(axis=2) > 0).sum())
                    row["max_255"] = round(float(delta.max()) * 255)
                else:
                    u, v = quality(x, cycles)
                    w, z = quality(y, cycles)
                    row.update(
                        {
                            "base_vs_cycles_db": u,
                            "core_vs_cycles_db": w,
                            "base_vs_cycles_ssim": v,
                            "core_vs_cycles_ssim": z,
                            "pass": int(q >= p and r >= s and w >= u and z >= v),
                        }
                    )
                if not panels and trial == 6:
                    grid.append(
                        [
                            (x, f"原版 32 spp    ·    种子 {seed}    ·    {ta:.1f} ms    ·    {p:.2f} dB"),
                            (y, f"新内核 6 spp    ·    {tb:.1f} ms    ·    {q:.2f} dB    ·    SSIM {r:.4f}"),
                            (ref, "独立原版参考    /    8192 spp"),
                        ]
                    )
                rows.append(row)
        csvout(folder / f"confirm_{scene}.csv", rows)
        if grid:
            sheet(folder / "confirm.png", "65 盏点光源    /    四组额外种子，32 对 6 spp", grid)


if __name__ == "__main__":
    {"run": run, "score": score, "repeat": repeat}[sys.argv[2]]()
