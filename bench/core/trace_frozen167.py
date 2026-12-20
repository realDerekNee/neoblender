"""Cross batches for image robustness. Never cross batches for time."""

import sys
from pathlib import Path

from trace_phone165 import FRESH, FROZEN, HOLD, label
from trace_score161 import load, pm, q, save


def evaluate(root):
    x, y = [root / f"round{i}" for i in (165, 167)]
    a, b = [load(p / "scores.json") for p in (x, y)]
    assert {v["seed"] for v in a} == set(FRESH)
    assert {v["seed"] for v in b} == set(HOLD)
    assert not set(FRESH) & set(HOLD)
    assert {v["reference"] for v in a + b} == {pm.digest(root / "round161/common.npy")}
    assert len({v["head"] for v in a + b}) == 1
    assert len({v["owner"] for v in a + b}) == 2
    control = [r for r in a + b if r["tag"] == "cycles"]
    assert len(control) == 6
    result = []
    pairs = []
    for cap, t in FROZEN:
        tag = label(cap, t)
        trials = [r for r in a + b if r["tag"] == tag]
        assert len(trials) == 6
        subset = []
        for r in trials:
            for cy in control:
                am, bm = r["linear"], cy["linear"]
                subset.append(
                    {
                        "tag": tag,
                        "seed": r["seed"],
                        "control": cy["seed"],
                        "strict": r["owner"] == cy["owner"],
                        "neo_noise": am["noise_pct"],
                        "cy_noise": bm["noise_pct"],
                        "margin": bm["noise_pct"] - am["noise_pct"],
                        "pass": q.passes(am, bm),
                    }
                )
        result.append(
            {
                "tag": tag,
                "max_noise": max(v["neo_noise"] for v in subset),
                "min_control": min(v["cy_noise"] for v in subset),
                "margin": min(v["margin"] for v in subset),
                "same": sum(v["pass"] and v["seed"] == v["control"] for v in subset),
                "valid": sum(v["pass"] for v in subset),
                "total": len(subset),
            }
        )
        pairs.extend(subset)
    save(y / "cross.csv", pairs)
    save(y / "frozen.csv", result)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]).resolve())
