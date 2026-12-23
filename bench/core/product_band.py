"""Compare the full-resolution and spatially varying OIDN paths on a matched trace."""

import sys

from product_focus import sample
from product_score import compare, root
from products import scenes

stage = "round23"
fixed = int(sys.argv[3])
settings = {"roi8": 8, "roi4": 4, "full": 0}

if sys.argv[2] == "run":
    for tag, step in settings.items():
        for s in scenes:
            label = f"{s}_{tag}"
            if (root / stage / (label + ".jsonl")).exists():
                continue
            sample(
                stage,
                "v23",
                s,
                12,
                144,
                "quality",
                tag,
                repeats=4,
                NB_CORE_AUX="selective",
                NB_WAVEFRONT=1,
                NB_CORE_LOBES=fixed,
                NB_CORE_ROI=step,
            )
            log = (root / stage / (label + ".log")).read_text().split("clear / flock")[-1]
            assert "region denoise failed" not in log and "preserving original" not in log
elif sys.argv[2] == "score":
    compare(stage, {s: list(settings) for s in scenes}, "单次降噪   /   平缓区域分辨率对照")
else:
    raise SystemExit("expected run or score")
