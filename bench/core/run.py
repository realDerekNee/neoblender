"""Mac benchmark jobs, serialized with quiet.py. Run from the worktree root."""

import json
import sys
from pathlib import Path

import quiet

root = Path(sys.argv[1]).resolve()
bins = Path("target/release/examples")
baseline = Path("target/core-baseline/gpu_bench")


def job(stage, label, *args):
    out = root / stage
    out.mkdir(parents=True, exist_ok=True)
    args = [str(a).replace("@", str(out)) for a in args]
    print(label, file=sys.stderr, flush=True)
    import contextlib
    import io

    for _ in range(4):
        data = io.StringIO()
        with contextlib.redirect_stdout(data):
            result = quiet.main(args.copy())
        if result == 75:
            continue
        if result:
            raise RuntimeError((label, result))
        for line in data.getvalue().splitlines():
            if json.loads(line).get("device", "metal") not in {"metal", "cpu"}:
                raise ValueError(line)
        (out / (label + ".jsonl")).write_text(data.getvalue())
        return
    raise RuntimeError("GPU contention during " + label)


def mix(scene, label, spp, w=640, h=360, runs=5):
    job("round1", label, "NB_RENDER_CORE=1", bins / "lightmix", scene, "@/" + label, w, h, spp, runs)


if __name__ == "__main__":
    for stage in sys.argv[2:]:
        if stage == "archive":
            job(
                "round1",
                "archive",
                "NB_WRITE_EXR=1",
                "NB_RENDER_CORE=1",
                bins / "relight_batch",
                "bench/core/dial.nb",
                "@/archive",
                640,
                360,
                64,
                "bench/core/edits.jsonl",
            )
        if stage == "one":
            mix("bench/core/dial.nb", "dial16", 16)
            mix("bench/core/dial.nb", "dial64", 64)
            mix("bench/scenes/q01_glass_transmission.nb", "glass16", 16)
            mix("bench/scenes/q02_caustics.nb", "caustic16", 16)
        if stage == "bvh":
            job("round1", "bvh", "NB_RENDER_CORE=0", bins / "bvh_core")
        if stage == "references":
            for scene, label in [
                ("bench/core/dial.nb", "dial"),
                ("bench/scenes/q01_glass_transmission.nb", "glass"),
                ("bench/scenes/q02_caustics.nb", "caustic"),
            ]:
                job(
                    "round1",
                    label + "_ref",
                    "REFERENCE=1",
                    "NB_ADAPTIVE=0",
                    bins / "lightmix",
                    scene,
                    "@/" + label + "_ref",
                    640,
                    360,
                    2048,
                    1,
                )
        if stage == "di":
            for mode in ["base", "off", "grid", "ris2", "ris4", "ris8"]:
                job(
                    "round2",
                    mode,
                    "NB_RENDER_CORE=" + str(int(mode != "base")),
                    "NB_CORE_DI=" + mode,
                    baseline if mode == "base" else bins / "gpu_bench",
                    "still",
                    "target/lanterns.nb",
                    640,
                    360,
                    "4,8,16,32,64",
                    4,
                    "@/" + mode,
                )
        if stage == "raw":
            for mode in ["base", "grid", "ris4"]:
                job(
                    "round2",
                    mode + "_raw",
                    "DENOISE=0",
                    "NB_ADAPTIVE=0",
                    "NB_RENDER_CORE=" + str(int(mode != "base")),
                    "NB_CORE_DI=" + mode,
                    "NB_DUMP_AOV=@/" + mode,
                    baseline if mode == "base" else bins / "gpu_bench",
                    "still",
                    "target/lanterns.nb",
                    640,
                    360,
                    "4,16,64,256",
                    2,
                    "@/" + mode + "_raw",
                )
        if stage == "ref":
            job(
                "round2",
                "ref8192",
                "DENOISE=0",
                "SEED=117",
                "NB_ADAPTIVE=0",
                "NB_DUMP_AOV=@/ref",
                baseline,
                "still",
                "target/lanterns.nb",
                640,
                360,
                8192,
                1,
                "@/ref",
            )
        if stage in {"as", "trace_gpu"}:
            for mode in ["default", "core"] if stage == "as" else []:
                job(
                    "round1",
                    "as_" + mode,
                    "NB_RENDER_CORE=" + str(int(mode == "core")),
                    "NB_CORE_DI=off",
                    bins / "core_bench",
                    "target/lanterns.nb",
                    "@/as_" + mode,
                    "post_1_6",
                )
            for mode in ["cpu", "gpu"] if stage == "as" else ["gpu"]:
                job(
                    "round1",
                    "trace_" + mode,
                    "NB_RENDER_CORE=1",
                    "NB_CORE_DI=off",
                    "BENCH_DEVICE=" + mode,
                    "DENOISE=0",
                    bins / "gpu_bench",
                    "still",
                    "target/lanterns.nb",
                    320,
                    180,
                    4,
                    4,
                    "@/trace_" + mode,
                )
        if stage == "denoise":
            for mode in ["metal-nn", "quality", "atrous", "none"]:
                job(
                    "round2",
                    "den_" + mode,
                    "NB_RENDER_CORE=1",
                    "NB_DENOISER=" + mode,
                    bins / "gpu_bench",
                    "still",
                    "target/lanterns.nb",
                    640,
                    360,
                    "4,16,64",
                    4,
                    "@/den_" + mode,
                )
        if stage == "reuse":
            job(
                "round2",
                "spatial",
                "NB_RENDER_CORE=1",
                "NB_CORE_DI=spatial",
                bins / "gpu_bench",
                "still",
                "target/lanterns.nb",
                640,
                360,
                "4,8,16,32,64",
                4,
                "@/spatial",
            )
            job(
                "round2",
                "spatial_raw",
                "DENOISE=0",
                "NB_ADAPTIVE=0",
                "NB_RENDER_CORE=1",
                "NB_CORE_DI=spatial",
                "NB_DUMP_AOV=@/spatial",
                bins / "gpu_bench",
                "still",
                "target/lanterns.nb",
                640,
                360,
                "4,16,64,256",
                2,
                "@/spatial_raw",
            )
        if stage == "adaptive":
            for mode, t, min_spp in [("adaptive", 0.02, 14), ("adaptive32", 0.02, 30), ("grid128", 0, 0)]:
                job(
                    "round2",
                    mode,
                    "NB_RENDER_CORE=1",
                    "NB_CORE_DI=grid",
                    "NB_ADAPTIVE=" + str(t),
                    "NB_ADAPTIVE_MIN=" + str(min_spp),
                    bins / "gpu_bench",
                    "still",
                    "target/lanterns.nb",
                    640,
                    360,
                    "32,64,128",
                    4,
                    "@/" + mode,
                )
        if stage in {"detail", "glass", "caustics", "dial"}:
            for name, scene in [
                ("glass", "bench/scenes/q01_glass_transmission.nb"),
                ("caustics", "bench/scenes/q02_caustics.nb"),
                ("dial", "bench/core/dial.nb"),
            ]:
                if stage != "detail" and name != stage:
                    continue
                for mode, settings, samples in [
                    ("ref", ["DENOISE=0", "SEED=117", "NB_ADAPTIVE=0"], "4096"),
                    ("base", [], "4,16,64,128"),
                    ("core", [], "4,16,64,128"),
                    ("nn", ["NB_DENOISER=metal-nn"], "4,16,32,64"),
                    ("high", ["NB_DENOISER=quality"], "4,16,32,64"),
                    ("adaptive", ["NB_ADAPTIVE=0.015", "NB_ADAPTIVE_MIN=30"], "64,128"),
                ]:
                    core = mode not in {"ref", "base"}
                    label = name + "_" + mode
                    job(
                        "round3",
                        label,
                        "NB_RENDER_CORE=" + str(int(core)),
                        *settings,
                        bins / "gpu_bench" if core else baseline,
                        "still",
                        scene,
                        640,
                        360,
                        samples,
                        1 if mode == "ref" else 4,
                        "@/" + label,
                    )

        if stage == "batch":
            for i in range(3):
                job(
                    "round1",
                    "batch" + str(i),
                    "NB_RENDER_CORE=1",
                    bins / "relight_batch",
                    "bench/core/dial.nb",
                    "@/batch" + str(i),
                    640,
                    360,
                    64,
                    "bench/core/edits.jsonl",
                    "--check",
                )
        if stage == "intersect":
            job("round1", "rays", bins / "rt_compare", "target/lanterns.nb")
        if stage == "metal_oidn":
            for name, scene in [
                ("glass", "bench/scenes/q01_glass_transmission.nb"),
                ("caustics", "bench/scenes/q02_caustics.nb"),
                ("dial", "bench/core/dial.nb"),
            ]:
                label = name + "_gpu_high"
                job(
                    "round3",
                    label,
                    "NB_RENDER_CORE=1",
                    "NB_DENOISER=quality",
                    "NB_OIDN_DEVICE=metal",
                    "NB_OIDN_DEBUG=1",
                    bins / "gpu_bench",
                    "still",
                    scene,
                    640,
                    360,
                    "16,32,64,128",
                    5,
                    "@/" + label,
                )
        if stage == "guided":
            import os

            scratch = Path(os.getenv("NB_BENCH_EXAMPLES", str(bins)))
            for method in ["guided", "guided8"]:
                job(
                    "round2",
                    method,
                    "NB_RENDER_CORE=1",
                    "NB_CORE_DI=" + method,
                    scratch / "gpu_bench",
                    "still",
                    "target/lanterns.nb",
                    640,
                    360,
                    "4,8,16,32,64",
                    4,
                    "@/" + method,
                )
                job(
                    "round2",
                    method + "_raw",
                    "NB_RENDER_CORE=1",
                    "NB_CORE_DI=" + method,
                    "NB_DUMP_AOV=@/" + method,
                    "DENOISE=0",
                    "NB_ADAPTIVE=0",
                    scratch / "gpu_bench",
                    "still",
                    "target/lanterns.nb",
                    640,
                    360,
                    "16,64,256",
                    2,
                    "@/" + method + "_raw",
                )
        if stage == "glass_guide":
            import os

            scratch = Path(os.getenv("NB_BENCH_EXAMPLES", str(bins)))
            for name, scene in [
                ("caustics", "bench/scenes/q02_caustics.nb"),
                ("glass", "bench/scenes/q01_glass_transmission.nb"),
            ]:
                for mode, settings, counts in [
                    ("guide", ["NB_DENOISER=metal-nn", "NB_CORE_GI=glass"], "4,16,32,64"),
                    ("raw", ["DENOISE=0", "NB_CORE_GI=off"], "16,64,256"),
                    ("guided_raw", ["DENOISE=0", "NB_CORE_GI=glass"], "16,64,256"),
                    (
                        "gpu_fast",
                        ["NB_DENOISER=oidn", "NB_OIDN_QUALITY=high", "NB_OIDN_DEVICE=metal"],
                        "16,32,64,128",
                    ),
                ]:
                    label = name + "_" + mode
                    job(
                        "round3",
                        label,
                        "NB_RENDER_CORE=1",
                        *settings,
                        scratch / "gpu_bench",
                        "still",
                        scene,
                        640,
                        360,
                        counts,
                        4,
                        "@/" + label,
                    )
        if stage == "fast_as":
            for trial in range(3):
                for core in (trial % 2, 1 - trial % 2):
                    label = "prepare_" + str(core) + "_" + str(trial)
                    job(
                        "round1",
                        label,
                        "NB_RENDER_CORE=" + str(core),
                        "NB_CORE_DI=off",
                        bins / "core_bench",
                        "target/lanterns.nb",
                        "@/" + label,
                        "post_1_6",
                    )
        if stage in {"sweep", "sweep_ref"}:
            from itertools import product

            # Three RGB choices per lamp. Capture counts as the neutral position.
            unit = [1.0, 1.0, 1.0]
            combos = product(
                [unit, [0.4, 0.66, 1.45], [1.35, 0.76, 0.45]],
                [unit, [1.6, 0.48, 0.18], [0.22, 0.65, 1.55]],
                [unit, [0.0, 0.0, 0.0], [0.65, 1.4, 1.5]],
            )
            assert next(combos) == (unit, unit, unit)
            dest = root / "round4"
            dest.mkdir(parents=True, exist_ok=True)
            commands = dest / "gains.jsonl"
            commands.write_text(
                "".join(
                    json.dumps({"gains": dict(zip(["key", "rim", "fill"], rgb, strict=True))}) + "\n"
                    for rgb in combos
                )
            )
            if stage == "sweep_ref":
                job(
                    "round4",
                    "ref",
                    "NB_ADAPTIVE=0",
                    "NB_RENDER_CORE=0",
                    baseline.parent / "sweep_full",
                    "bench/core/dial.nb",
                    "@/ref",
                    640,
                    360,
                    1024,
                    commands,
                    "--reference",
                )
            else:
                for trial in range(4):
                    for side in ["core", "base"] if trial % 2 == 0 else ["base", "core"]:
                        label = side + str(trial)
                        job(
                            "round4",
                            label,
                            "NB_RENDER_CORE=" + str(int(side == "core")),
                            bins / "relight_batch" if side == "core" else baseline.parent / "sweep_full",
                            "bench/core/dial.nb",
                            "@/" + label,
                            640,
                            360,
                            64,
                            commands,
                            *(["--warm"] if trial else []),
                        )
