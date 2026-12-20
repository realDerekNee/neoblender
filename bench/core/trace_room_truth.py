"""Re-evaluate both original assets at the exact diagnostic resolution. CPU only."""

import json
import sys
from pathlib import Path


def blender(job):
    import bpy
    import numpy as np

    dest = Path(job["dest"])
    actual = {}
    for name, spec in job["scenes"].items():
        bpy.ops.wm.open_mainfile(
            filepath=spec["blend"], load_ui=False, use_scripts=False
        )
        sc = bpy.context.scene
        c = sc.cycles
        r = sc.render
        r.engine = "CYCLES"
        c.device = "CPU"
        c.denoising_use_gpu = False
        c.denoiser = "OPENIMAGEDENOISE"
        c.use_animated_seed = False
        c.use_adaptive_sampling = False
        c.time_limit = 0
        c.use_denoising = True
        r.threads_mode = "FIXED"
        r.threads = 2
        r.use_persistent_data = True
        r.resolution_x = round(360 * r.resolution_x / r.resolution_y)
        r.resolution_y = 360
        r.resolution_percentage = 100
        r.use_border = r.use_sequencer = r.use_compositing = r.film_transparent = False
        r.dither_intensity = 0
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "None"
        sc.view_settings.gamma = 1
        sc.view_settings.use_curve_mapping = False
        if sc.animation_data and sc.animation_data.action:
            for layer in sc.animation_data.action.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        for curve in bag.fcurves:
                            if curve.data_path == "cycles.seed":
                                curve.mute = True
        for layer in sc.view_layers:
            layer.samples = 0
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_depth = "32"
        r.image_settings.color_mode = "RGB"
        assert (r.resolution_x, sc.frame_current, sc.view_settings.exposure) == (
            spec["width"],
            spec["frame"],
            spec["exposure"],
        )
        for samples in job["samples"]:
            c.samples = samples
            for seed in job["seeds"]:
                c.seed = seed
                sc.update_tag()

                def check(sc=sc, seed=seed, samples=samples, spec=spec):
                    ev = sc.evaluated_get(bpy.context.evaluated_depsgraph_get()).cycles
                    assert (
                        ev.device == "CPU"
                        and not ev.denoising_use_gpu
                        and not ev.use_animated_seed
                        and ev.seed == seed
                        and ev.samples == samples
                    )
                    values = {key: getattr(ev, key) for key in spec["settings"]}
                    assert values == spec["settings"], (values, spec["settings"])
                    return values

                settings = check()
                key = f"{name}_{samples}_{seed}"
                path = dest / f"{key}.exr"
                r.filepath = str(path)
                print("CPU BEGIN", key, flush=True)
                assert bpy.ops.render.render(write_still=True) == {"FINISHED"}
                check()
                im = bpy.data.images.load(str(path), check_existing=False)
                a = np.empty(360 * r.resolution_x * 4, dtype=np.float32)
                im.pixels.foreach_get(a)
                rgb = a.reshape(360, r.resolution_x, 4)[::-1, :, :3]
                assert np.isfinite(rgb).all() and rgb.mean() > 0
                rgb.astype("<f4").tofile(path.with_suffix(".f32"))
                bpy.data.images.remove(im)
                path.unlink()
                actual[key] = {
                    "seed": seed,
                    "device": "CPU",
                    "settings": settings,
                    "mean": float(rgb.mean()),
                    "oidn_gpu": c.denoising_use_gpu,
                    "quality": c.denoising_quality,
                    "prefilter": c.denoising_prefilter,
                }
                (dest / "actual.json").write_text(json.dumps(actual, indent=2))
                print("CPU OK", key, actual[key]["mean"], flush=True)


def run(root):
    import os
    import subprocess

    from metal_batch import BLENDER
    from trace_production_r8 import LOCAL, SCENES, load, pm

    targets = Path("../nb-integrated-r4/target/scenes")
    d = root / "round149/cpu"
    d.mkdir(exist_ok=True)
    spec = {
        "dest": str(d),
        "samples": [32, 128],
        "seeds": [42, 1877, 37447],
        "scenes": {},
    }
    for name in SCENES:
        s = load(LOCAL / name / "scene.json")
        f = (
            targets
            / (
                "classroom/classroom.blend"
                if name == "classroom"
                else "monster_under_the_bed_sss_demo_by_metin_seven.blend"
            )
        ).resolve(strict=True)
        settings = load(root / f"round141/{name}_input.json")["cycles"] | {
            "pixel_filter_type": s["limits"]["source_filter"],
            "filter_width": s["limits"]["width"],
        }
        spec["scenes"][name] = {
            "blend": str(f),
            "sha": pm.digest(f),
            "settings": settings,
            "width": s["width"],
            "frame": s["frame"],
            "exposure": s["exposure"],
        }
    plan = d / "plan.json"
    plan.write_text(json.dumps(spec, indent=2))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_"))}
    with (d / "blender.log").open("w") as log:
        subprocess.run(
            [
                BLENDER,
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "-t",
                "2",
                "--python-exit-code",
                "2",
                "--python",
                Path(__file__).resolve(),
                "--",
                plan,
            ],
            check=True,
            env=env
            | {
                "OIDN_DEFAULT_DEVICE": "CPU",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "1",
            },
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    assert len(load(d / "actual.json")) == 12


if __name__ == "__main__":
    if "--" in sys.argv:
        blender(json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text()))
    else:
        run(Path(sys.argv[1]).resolve())
