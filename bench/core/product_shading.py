"""Cost and convergence on independent single images. All production jobs use quiet.main."""

import sys

from product_focus import sample
from product_score import compare, root
from products import render, scenes


def measure(scene, name, fixed, profile=False):
    label = ("pass_" if profile else "") + name
    stage = "round22"
    if (root / stage / f"{scene}_{label}.jsonl").exists():
        return
    opts = {"NB_CORE_LOBES": int(fixed), "NB_WAVEFRONT": 1}
    if profile:
        render(
            stage,
            "v22",
            scene,
            label,
            8,
            4,
            NB_DEBUG=1,
            NB_PROFILE_PASSES=1,
            raw=True,
            **opts,
        )
    else:
        sample(
            stage,
            "v22",
            scene,
            12,
            144,
            "quality",
            label,
            repeats=4,
            NB_CORE_AUX="selective",
            **opts,
        )


def rect_profiles():
    """Alternate the order. The production comparison uses independent full renders."""
    stage = "round39"
    for i, scene in enumerate(scenes):
        for choice in (0, 1) if i % 2 == 0 else (1, 0):
            label = "pass_rect" if choice else "pass_local"
            if (root / stage / f"{scene}_{label}.jsonl").exists():
                continue
            render(
                stage,
                "v39",
                scene,
                label,
                8,
                4,
                NB_DEBUG=1,
                NB_PROFILE_PASSES=1,
                raw=True,
                NB_CORE_LOBES=1,
                NB_WAVEFRONT=1,
                NB_CORE_RECT=choice,
            )


if __name__ == "__main__":
    if sys.argv[2] == "rect":
        rect_profiles()
    elif sys.argv[2] == "run":
        for profile in (False, True):
            for i, scene in enumerate(scenes):
                for fixed in (True, False) if i % 2 == 0 else (False, True):
                    measure(scene, "fixed" if fixed else "packed", fixed, profile)
    else:
        compare(
            "round22",
            {s: ["fixed", "packed"] for s in scenes},
            "材质分量固定索引   /   同采样对照",
        )
