"""Confirm an integrated build with one fixed recipe and separately tuned settings."""

import sys

from product_focus import sample
from product_score import compare, root, rows_of
from products import scenes

seeds = (42, 909, 175)


def universal(seed):
    # All three flags, prefix, sampling cap and denoiser are common to
    # every scene. Only the renderer can examine material data.
    for scene in scenes:
        sample(
            "round16",
            "v16",
            scene,
            32,
            160,
            "quality",
            f"shared{seed}",
            seed=seed,
            NB_CORE_AUX="clean",
            NB_WAVEFRONT=1,
            repeats=4,
        )


def sweep():
    universal(42)
    for scene, n, counts in zip(scenes, (24, 16, 8), ("96,112,128", "128,144,160", "64,80,96")):
        sample(
            "round16",
            "v16",
            scene,
            n,
            counts,
            "quality",
            "targeted",
            NB_CORE_AUX="clean",
            NB_WAVEFRONT=int(scene != "phone_dark"),
            adaptive=0.05 if scene == "speaker_light" else 0.01,
            repeats=4,
        )


def check():
    for seed in seeds[1:]:
        universal(seed)


def score15():
    compare(
        "round15", {s: ["full", "normal", "clean"] for s in scenes}, "暗反射与降噪辅助通道   /   同画质门槛"
    )


def score16():
    compare("round16", {s: ["shared42", "targeted"] for s in scenes}, "集成复测   /   逐场景选最快达标档")


def shared():
    from shutil import copyfile

    from score import csvout

    d = root / "round16"
    combined = []
    # Score the same recipe at three seeds, separately from model selection.
    for seed in seeds:
        compare(
            "round16",
            {s: [f"shared{seed}"] for s in scenes},
            f"统一设置   /   32 → 160 spp   /   种子 {seed}",
        )
        if seed == 42:
            copyfile(d / "compare.png", d / "shared.png")
        for row in rows_of(d / "speed.csv"):
            if row["engine"] == "prototype":
                combined.append(dict(row, seed=seed))
    csvout(d / "shared.csv", combined)
    score16()


if __name__ == "__main__":
    {"sweep": sweep, "check": check, "score15": score15, "score16": score16, "shared": shared}[sys.argv[2]]()
