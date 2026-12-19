"""Verify the opt-in production path without any shader ablations."""

import sys

from product_final import seeds as initial_seeds
from product_focus import sample
from product_score import compare, root, rows_of
from products import scenes
from score import csvout

profile = sys.argv[3] if len(sys.argv) > 3 else "shared"
stage = {"tuned": "round20", "shared": "round19", "holdout": "round21"}[profile]
seeds = (365, 2027, 7919) if profile == "holdout" else initial_seeds
tuned = profile == "tuned"
tag = "tuned" if tuned else "shared"
recipes = dict(zip(scenes, [(12, 112), (16, 144), (8, 80)])) if tuned else dict.fromkeys(scenes, (12, 144))
title = "按场景设置采样预算" if tuned else "统一设置   /   12 → 144 spp"


def run():
    for seed in seeds:
        for scene in scenes:
            first, cap = recipes[scene]
            sample(
                stage,
                "v19" if stage == "round19" else "v20",
                scene,
                first,
                cap,
                "quality",
                f"{tag}{seed}",
                seed=seed,
                NB_CORE_AUX="selective",
                NB_WAVEFRONT=1,
                repeats=4,
            )


def score():
    # Include all seeds, including misses. Keep the first seed for the contact sheet.
    rows = []
    for seed in reversed(seeds):
        compare(stage, {s: [f"{tag}{seed}"] for s in scenes}, f"{title}   /   种子 {seed}")
        for s in scenes:
            log = (root / stage / f"{s}_{tag}{seed}.log").read_text().split("clear / flock")[-1]
            assert f"/921600 after {recipes[s][0]}" in log, (s, seed)
            assert "preserving original OIDN output" not in log and "DISCARD" not in log
        rows.extend(
            dict(r, seed=seed) for r in rows_of(root / stage / "speed.csv") if r["engine"] == "prototype"
        )
    rows.sort(key=lambda r: seeds.index(r["seed"]))
    csvout(root / stage / (tag + ".csv"), rows)
    csvout(
        root / stage / "measurements.csv",
        [{k: v for k, v in r.items() if k not in ("vs_classic", "vs_cycles", "seed")} for r in rows],
    )


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[2]]()
