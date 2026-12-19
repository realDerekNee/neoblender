"""Predeclared sample counts on fresh seeds and a paired area-light fallback test."""

import sys

from run import baseline, bins, job, root
from score import csvout, pixels, quality, records, sheet

folder = root / "round2"
seeds = (37, 95, 151, 227)


def run():
    for scene in ("panels", "lanterns"):
        for i, seed in enumerate(seeds):
            for core in (i % 2, 1 - i % 2):
                label = f"check_{scene}_{seed}_{core}"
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
    {"run": run, "score": score}[sys.argv[2]]()
