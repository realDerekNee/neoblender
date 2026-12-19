"""Use identical trace settings within each set of filter comparisons."""

import sys

from product_focus import sample
from product_score import compare
from products import scenes


def modes(scene):
    return (
        ("high", "balanced", "fast", "albedo") if scene == "perfume_glass" else ("high", "balanced", "fast")
    )


def sweep():
    for scene, n, samples in zip(scenes, (24, 16, 8), ("96,112,128", "144,160", "80,96,112")):
        for variant in modes(scene):
            sample(
                "round17",
                "v17",
                scene,
                n,
                samples,
                "quality",
                variant,
                NB_WAVEFRONT=1,
                NB_CORE_AUX="clean",
                NB_BENCH_FILTER=variant,
                adaptive=0.05 if scene == "speaker_light" else 0.01,
            )


if __name__ == "__main__":
    if sys.argv[2] == "sweep":
        sweep()
    elif sys.argv[2] == "score":
        compare("round17", {s: modes(s) for s in scenes}, "降噪器质量档与辅助通道   /   固定波前采样")
    else:
        raise ValueError(sys.argv[2])
