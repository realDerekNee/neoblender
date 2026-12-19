"""Single-frame sample allocation. No input cached from another view or seed."""

import sys

from products import render, scenes


def sample(stage, version, scene, n, ceiling, den, tag, *, seed=42, repeats=3, adaptive=0.01, **env):
    if den == "high":
        den = "oidn"
        env.update(NB_OIDN_DEVICE="metal", NB_OIDN_QUALITY="high")
    return render(
        stage,
        version,
        scene,
        tag,
        ceiling,
        repeats,
        seed=seed,
        den=den,
        adaptive=adaptive,
        NB_CORE_FOCUS=n,
        NB_DEBUG=1,
        **env,
    )


def screen():
    for scene, n, ceiling, alt in zip(
        scenes, (16, 16, 8), ("128,192,256", "128,160,192", "96,128,160"), ("quality", "quality", "quality")
    ):
        for den in (alt, "high"):
            tag = f"s{n}_{den}"
            sample("round14", "packed", scene, n, ceiling, den, tag, NB_WAVEFRONT=int(scene != "phone_dark"))
    # Measure the benefit of compaction with the same pilot and denoiser.
    for scene, n in zip(scenes, (8, 8, 16)):
        sample("round14", "packed", scene, n, "128,192", "quality", "compact")


def deepen():
    for scene, prefix, ceilings in zip(scenes, (24, 48, 8), ("112,128,160", "160,192,224", "64,80")):
        sample(
            "round14",
            "final",
            scene,
            prefix,
            ceilings,
            "quality",
            "deep",
            NB_WAVEFRONT=int(scene != "phone_dark"),
            adaptive=0.05 if scene == "speaker_light" else 0.01,
        )
    sample("round14", "final", "phone_dark", 32, "96,112,128", "quality", "flat32")
    sample("round14", "final", "perfume_glass", 64, "160,192", "quality", "flat64")
    sample(
        "round14", "final", "speaker_light", 12, "64,80,96", "high", "flat12", NB_WAVEFRONT=1, adaptive=0.05
    )


def auxiliaries():
    for scene, n, ceilings in zip(scenes, (24, 16, 8), ("128,160", "144,176", "80,96")):
        for aux in ("full", "clean", "normal"):
            sample(
                "round15",
                "v15",
                scene,
                n,
                ceilings,
                "quality",
                aux,
                NB_CORE_AUX=aux,
                NB_WAVEFRONT=int(scene != "phone_dark"),
                adaptive=0.05 if scene == "speaker_light" else 0.01,
            )


def score():
    from product_score import compare

    names = {}
    for scene, n, m in zip(scenes, (8, 8, 16), (16, 16, 8)):
        names[scene] = [
            f"p{n}_metal-nn",
            f"p{n}_quality",
            f"s{m}_quality",
            f"s{m}_high",
            "compact",
            "deep",
            "flat" + str(dict(zip(scenes, (32, 64, 12)))[scene]),
        ]
    compare("round14", names, "稀疏采样与降噪   /   单帧   ·   同画质门槛")


if __name__ == "__main__":
    {"screen": screen, "deepen": deepen, "aux": auxiliaries, "score": score}[sys.argv[2]]()
