"""Measure one or two stopping decisions, with all other settings identical across subjects."""

import sys

from product_focus import sample
from product_score import compare, root
from products import scenes


def trial(stage, version, scene, name, pilot, refine, cap, roi, fixed, seed=42, **extra):
    label = f"{scene}_{name}"
    dest = root / stage
    if (dest / (label + ".jsonl")).exists():
        return
    sample(
        stage,
        version,
        scene,
        pilot,
        cap,
        "quality",
        name,
        repeats=4,
        seed=seed,
        NB_CORE_AUX="selective",
        NB_WAVEFRONT=1,
        NB_CORE_LOBES=fixed,
        NB_CORE_ROI=roi,
        NB_CORE_REFINE=refine,
        **extra,
    )
    log = (dest / (label + ".log")).read_text().split("clear / flock")[-1]
    for text in ("region denoise failed", "preserving original", "Metal retry", "DISCARD"):
        assert text not in log
    early = extra.get("NB_CORE_OPAQUE_REFINE", 0)
    if early and "trans false" in log:
        refine = min(early, refine)
    for stop in [pilot, refine]:
        if stop:
            assert log.count(f"/921600 after {stop}\n") == 4, (label, stop)


if __name__ == "__main__":
    action, version, fixed, roi = sys.argv[2:6]
    stage = "round" + version[1:]
    labels = sys.argv[6:]
    assert labels
    if action == "run":
        for name in labels:
            pilot, mid, cap = map(int, name.split("_"))
            for s in scenes:
                trial(stage, version, s, name, pilot, mid, cap, int(roi), int(fixed))
    elif action == "score":
        compare(stage, {s: labels for s in scenes}, "按两次采样结果分配着色工作   /   720p")
    else:
        raise SystemExit("expected run or score")
