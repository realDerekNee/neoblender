"""Attribute squared display error across three seeds, without feeding references to the renderer."""

import json
import sys

import numpy as np
from product_score import Ref, root, rows_of, studio, subjects
from score import csvout, pixels, records

references = json.loads((studio / "eq5/results.json").read_text())
for stage in sys.argv[2:]:
    folder = root / stage
    rows = []
    for scene in subjects:
        ref = Ref(references[scene]["nbref"]["png"])
        trials = [r for r in rows_of(folder / "shared.csv") if r["scene"] == scene]
        assert len(trials) == len({r["seed"] for r in trials}) == 3
        frames = []
        for trial in trials:
            (rec,) = records(folder / f"{scene}_{trial['setting']}.jsonl")
            frames.append(pixels(rec["png"]) * 255)
        stack = np.stack(frames)
        mse = ((stack - 255 * ref.x) ** 2).mean(axis=(0, -1))
        # The unbiased across-seed estimate is descriptive, not a bound
        # or a clean separation of bias from finite-reference noise.
        variance = stack.var(axis=0, ddof=1).mean(-1)
        level = ref.x.mean(axis=-1) * 255
        regions = {
            "all": np.ones_like(ref.edges),
            "detail": ref.edges,
            "other": ~ref.edges,
            "dark": level < 20,
            "mid": (level >= 20) & (level < 235),
            "bright": level >= 235,
        }
        for region, mask in regions.items():
            square = mse[mask].sum()
            rows.append(
                {
                    "scene": scene,
                    "region": region,
                    "pixels": int(mask.sum()),
                    "area_pct": round(mask.mean() * 100, 3),
                    "sse_pct": round(square / mse.sum() * 100, 3),
                    "rms_255": round(float(np.sqrt(mse[mask].mean())), 4) if mask.any() else "",
                    "variance_over_mse": round(variance[mask].sum() / square, 4) if square else "",
                }
            )
    csvout(folder / "residual.csv", rows)
