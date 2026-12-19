"""Confirm a frozen per-image rule across seeds. No variance map or image is shared between runs."""

import json
import sys

from product_refine import trial
from product_score import compare, root, rows_of
from products import scenes
from score import csvout


def main():
    action, stage, version, fixed, roi, pilot, mid, cap, raw_seeds = sys.argv[2:11]
    surround = int(sys.argv[11]) if len(sys.argv) > 11 else 0
    early_span = int(sys.argv[12]) if len(sys.argv) > 12 else 0
    assert early_span in (0, 1)
    d = root / stage
    d.mkdir(exist_ok=True)
    seeds = [int(v) for v in raw_seeds.split(",")]
    assert len(set(seeds)) == len(seeds) == 3
    shot = {
        "binary": version,
        "fixed": int(fixed),
        "stride": int(roi),
        "pilot": int(pilot),
        "mid": int(mid),
        "cap": int(cap),
        "seeds": seeds,
    }
    if surround:
        shot["surround"] = surround
    if early_span:
        shot["early_span"] = early_span
    file = d / "recipe.json"
    if file.exists():
        assert json.loads(file.read_text()) == shot
    else:
        file.write_text(json.dumps(shot, indent=2) + "\n")
    if action == "run":
        for seed in seeds:
            for scene in scenes:
                trial(
                    stage,
                    version,
                    scene,
                    f"shared{seed}",
                    int(pilot),
                    int(mid),
                    int(cap),
                    int(roi),
                    int(fixed),
                    seed=seed,
                    NB_CORE_SURROUND=surround,
                    NB_CORE_EARLY_SPAN=early_span,
                )
    elif action == "score":
        rows = []
        title = " → ".join(n for n in [str(surround), pilot, mid, cap] if n != "0")
        for seed in reversed(seeds):
            compare(
                stage,
                {s: [f"shared{seed}"] for s in scenes},
                f"统一 {title} spp   /   种子 {seed}",
            )
            rows.extend(
                dict(v, seed=seed) for v in rows_of(d / "speed.csv") if v["engine"] == "prototype"
            )
        rows.sort(key=lambda r: seeds.index(r["seed"]))
        csvout(d / "shared.csv", rows)
        csvout(
            d / "measurements.csv",
            [
                {k: v for k, v in r.items() if k not in ("vs_classic", "vs_cycles", "seed")}
                for r in rows
            ],
        )
    else:
        raise SystemExit("expected run or score")


if __name__ == "__main__":
    main()
