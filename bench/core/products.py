"""Measure single-frame Metal work. Use a pinned Studio source snapshot and frozen inputs."""

import contextlib
import json
import os
import sys
from pathlib import Path

from run import job, root

work = Path("target/single")
scenes = ("phone_dark", "perfume_glass", "speaker_light")
os.environ.update(BENCH_REQUIRE_GPU="1", BENCH_DEVICE="gpu", NB_CORE_DIFFUSE="0", NB_BENCH_STOP_ON_RESET="1")
os.environ["NB_CACHE_DIR"] = str((work / "cache").resolve())


def render(
    stage, version, scene, tag, spp, repeats=3, *, seed=42, den="auto", adaptive=0, raw=False, **options
):
    label = f"{scene}_{tag}"
    dest = root / stage
    dest.mkdir(parents=True, exist_ok=True)
    env = {"NB_RENDER_CORE": 1, "SEED": seed, "DENOISE": int(not raw), "NB_ADAPTIVE": adaptive}
    if den != "auto":
        env["NB_DENOISER"] = den
    env.update(options)
    print(label, flush=True)
    with (dest / f"{label}.log").open("a") as log, contextlib.redirect_stderr(log):
        job(
            stage,
            label,
            *(f"{k}={v}" for k, v in env.items()),
            work / version / "gpu_bench",
            "still",
            work / "scenes" / (scene + ".nb"),
            1280,
            720,
            spp,
            repeats,
            "@/" + label,
        )
    rows = [json.loads(x) for x in (dest / f"{label}.jsonl").read_text().splitlines()]
    assert all((x["scene"], x["device"], x["w"], x["h"]) == (scene, "metal", 1280, 720) for x in rows)
    assert [x["spp"] for x in rows] == list(map(int, str(spp).split(",")))
    print("  ", [(x["spp"], round(x["warm_ms"], 2), x["denoiser"]) for x in rows], flush=True)
    return rows


def profile():
    for scene in scenes:
        render("round13", "prev", scene, "ordinary", 8, NB_DEBUG=1, raw=True)
        render("round13", "prev", scene, "wf", 8, NB_WAVEFRONT=1, NB_DEBUG=1, raw=True)
        render(
            "round13", "prev", scene, "profile", 8, NB_PROFILE_PASSES=1, NB_WAVEFRONT=1, NB_DEBUG=1, raw=True
        )


def bands():
    for scene in scenes:
        if scene == "perfume_glass":
            render("round13", "bands", scene, "planes", 16, 1, raw=True, NB_DUMP_AOV="@/" + scene + "_planes")
        if scene != "perfume_glass":
            for band in ("0", "auto", "small"):
                render(
                    "round13",
                    "bands",
                    scene,
                    "band" + band,
                    16,
                    3,
                    NB_CORE_BANDS=band,
                    NB_DEBUG=1,
                    raw=True,
                    NB_DUMP_AOV="@/" + scene + "_band" + band,
                )
        render("round13", "bands", scene, "cap", 128, 4)

    for scene in scenes:
        render(
            "round13", "no_nee", scene, "ablate", 8, NB_PROFILE_PASSES=1, NB_WAVEFRONT=1, NB_DEBUG=1, raw=True
        )


def pilot():
    for scene in scenes:
        prefix = 8 if scene != "speaker_light" else 16
        for den in ("metal-nn", "quality"):
            render(
                "round14",
                "focus",
                scene,
                f"p{prefix}_" + den,
                "128,192",
                3,
                NB_CORE_FOCUS=prefix,
                NB_CORE_PACK=int(scene=="perfume_glass"),
                NB_DEBUG=1,
                den=den,
                adaptive=0.01,
            )


def replay(offsets=(2942, 7532, 5246), version="replay"):
    for start in offsets:
        for band in ("auto", "0"):
            tag = f"w{start}_{band}"
            render(
                "round13",
                version,
                "phone_dark",
                tag,
                2,
                6,
                raw=True,
                NB_CORE_BANDS=band,
                NB_DEBUG=1,
                NB_REPLAY_OFFSET=start,
                NB_DUMP_AOV="@/phone_dark_" + tag,
            )


def match():
    for scene, den, spp, threshold in zip(
        scenes, ("auto", "metal-nn", "quality"), (512, 256, 64), (0.05, 0, 0)
    ):
        render("round13", "bands", scene, "match", spp, 4, den=den, adaptive=threshold)


def adjacent():
    # 128 misses very narrowly. Test a predetermined nearby budget for
    # every scene, never widen the gate to hide the rounding differences.
    for scene in scenes:
        render("round13", "diag", scene, "adjacent", "132,144", 4)


def paced(spp=1024):
    render(
        "round13", "guarded", "phone_dark", f"paced{spp}", spp, 1, raw=True, NB_DEBUG=1, NB_CORE_DIAGNOSTICS=1
    )


if __name__ == "__main__":
    {
        "profile": profile,
        "adjacent": adjacent,
        "replay": replay,
        "short": lambda: replay((428, 5810, 2168), "windows"),
        "match": match,
        "paced": paced,
        "long": lambda: paced(8192),
        "bands": bands,
        "pilot": pilot,
    }[sys.argv[2]]()
