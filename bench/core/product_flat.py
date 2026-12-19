"""Keep the final OIDN network at full quality. Compare paired guide or flat-patch changes."""

import sys

from product_focus import sample
from product_score import compare

cases = {
    "phone_dark": [(8, "112,128,160", ("high", "flat")), (12, "112,128,160", ("high", "flat"))],
    "perfume_glass": [(16, "128,144,160", ("guides5", "guides4", "albedo4", "albedo"))],
    "speaker_light": [(8, "64,80,96", ("high", "flat"))],
}


def run():
    for s, opts in cases.items():
        for n, caps, modes in opts:
            for mode in modes:
                sample(
                    "round18",
                    "v18",
                    s,
                    n,
                    caps,
                    "quality",
                    f"{mode}_p{n}",
                    NB_BENCH_FILTER=mode,
                    NB_CORE_AUX="clean",
                    NB_WAVEFRONT=1,
                    repeats=4,
                )


def score():
    compare(
        "round18",
        {s: [f"{m}_p{n}" for n, _, modes in opts for m in modes] for s, opts in cases.items()},
        "高质量颜色网络   /   平坦区残差与预滤",
    )


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[2]]()
