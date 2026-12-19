"""Verify the opt-in production path without any shader ablations."""

import sys

from product_final import seeds
from product_focus import sample
from product_score import compare, root, rows_of
from products import scenes
from score import csvout

stage = "round19"


def run():
    for seed in seeds:
        for scene in scenes:
            sample(
                stage,
                "v19",
                scene,
                12,
                144,
                "quality",
                f"shared{seed}",
                seed=seed,
                NB_CORE_AUX="selective",
                NB_WAVEFRONT=1,
                repeats=4,
            )


def score():
    # Include all seeds, including misses. Keep seed 42 for the contact sheet.
    rows = []
    for seed in reversed(seeds):
        compare(
            stage, {s: [f"shared{seed}"] for s in scenes}, f"统一设置   /   12 → 144 spp   /   种子 {seed}"
        )
        for s in scenes:
            log = (root / stage / f"{s}_shared{seed}.log").read_text().split("clear / flock")[-1]
            assert "preserving original OIDN output" not in log and "DISCARD" not in log
        rows.extend(
            dict(r, seed=seed) for r in rows_of(root / stage / "speed.csv") if r["engine"] == "prototype"
        )
    rows.sort(key=lambda r: seeds.index(r["seed"]))
    csvout(root / stage / "shared.csv", rows)
    csvout(
        root / stage / "measurements.csv",
        [{k: v for k, v in r.items() if k not in ("vs_classic", "vs_cycles", "seed")} for r in rows],
    )


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[2]]()
