"""Match the R2 transport budget on Studio's three product exports.

Separate per-renderer leases; never use an old studio time as the denominator.
For investigation only: the exports are not part of R2's official nine fixtures.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import metal_batch as mb

work = Path("target/single").resolve()
binary = work / "v56/gpu_bench"
subjects = ("phone_dark", "perfume_glass", "speaker_light")
seeds = (233, 9941, 365)
spp = 64
w, h = 768, 432
flags = {
    "reference": {"NB_RENDER_CORE": "0", "NB_OIDN_DEVICE": "metal"},
    "core": {},
    "means": {"NB_CORE_LAYER_MEAN": "1"},
    "slots": {"NB_CORE_LAYER_MEAN": "1", "NB_CORE_LOBES": "1"},
    "fixed": {"NB_CORE_LAYER_MEAN": "1", "NB_CORE_LOBES": "2"},
    "queued": {
        "NB_CORE_LAYER_MEAN": "1",
        "NB_CORE_LOBES": "2",
        "NB_CORE_OIDN_BATCH": "1",
    },
    "roi": {
        "NB_CORE_LAYER_MEAN": "1",
        "NB_CORE_LOBES": "2",
        "NB_CORE_OIDN_BATCH": "1",
        "NB_CORE_AUX": "selective",
        "NB_CORE_ROI": "16",
        "NB_CORE_GLASS_AUX": "albedo",
    },
}
common = {
    "BENCH_DEVICE": "gpu",
    "BENCH_REQUIRE_GPU": "1",
    "DENOISE": "1",
    "NB_DEBUG": "1",
    "NB_CORE_PACED": "1",
    "NB_OIDN_DEBUG": "1",
    "NB_DEVICE": "gpu",
    "NB_RENDER_CORE": "1",
    "NB_WAVEFRONT": "1",
    "NB_PHYSICS_REFERENCE": "1",
    "NB_DENOISER": "quality",
    "NB_CORE_DIFFUSE": "0",
    "NB_ADAPTIVE": "0",
    "RAYON_NUM_THREADS": "5",
}
# First two seeds match the physical probes, the third is a cross-check.
groups = {
    "cycles": [("cycles", seeds)],
    "reference": [("reference", seeds)],
    "core": [("core", seeds)],
    "candidate": [("queued", seeds)],
    "ablations": [
        (variant, seeds[:1]) for variant in ("means", "slots", "fixed", "roi")
    ],
}


def blender_script():
    return (
        """
import json,sys
from pathlib import Path
import bpy
import numpy as np

plan=Path(sys.argv[sys.argv.index('--')+1])
job=json.loads(plan.read_text())
records={}
for key,v in job['cases'].items():
    bpy.ops.wm.open_mainfile(filepath=v['blend'],load_ui=False,use_scripts=False)
    s=bpy.context.scene
    s.frame_set(s.frame_start)
    s.render.engine='CYCLES'
"""
        + mb.ENABLE
        + """
    settings={**job['cycles'],'samples':v['spp'],'seed':v['seed']}
    for k,value in settings.items():
        setattr(s.cycles,k,value)
    actual={k:getattr(s.cycles,k) for k in settings}
    assert actual==settings, (actual,settings)
    s.render.resolution_x,s.render.resolution_y=v['w'],v['h']
    s.render.resolution_percentage=100
    s.render.use_border=False
    s.render.dither_intensity=0
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='32'
    s.render.image_settings.color_mode='RGB'
    dest=plan.with_name(key+'.exr')
    s.render.filepath=str(dest)
"""
        + mb.TIMED
        + """
    im=bpy.data.images.load(str(dest),check_existing=False)
    pixels=np.empty(v['h']*v['w']*4,dtype=np.float32)
    im.pixels.foreach_get(pixels)
    rgb=pixels.reshape(v['h'],v['w'],4)[::-1,:,:3]
    assert np.isfinite(rgb).all() and rgb.mean()>0
    rgb.astype('<f4').tofile(dest.with_suffix('.f32'))
    dest.unlink()
    records[key]={'ms':ms[1:],'first_ms':ms[0],'gross':gross,'write':write,'settings':actual,
                  'devices':devices,'version':bpy.app.version_string,'view':s.view_settings.view_transform,
                  'lens':s.camera.data.lens,'shape':list(rgb.shape)}
    print('PAIR',key,records[key],flush=True)
    plan.with_name('actual.json').write_text(json.dumps(records,indent=2))
"""
    )


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def config(root):
    official = json.loads(
        (root / "physics-r2/c5bf6344c293/cycles/physics/plan.json").read_text()
    )
    settings = {
        **official["cycles"],
        "use_denoising": True,
        "denoiser": "OPENIMAGEDENOISE",
        "denoising_use_gpu": True,
        "denoising_prefilter": "ACCURATE",
        "denoising_quality": "HIGH",
    }
    cases = {}
    for scene in subjects:
        blend = root.parent / "round1/eq5/blend" / (scene + ".blend")
        nb = work / "scenes" / (scene + ".nb")
        for seed in seeds:
            cases[f"{scene}_{seed}"] = {
                "blend": str(blend),
                "blend_sha256": digest(blend),
                "nb": str(nb),
                "sha256": digest(nb),
                "seed": seed,
                "w": w,
                "h": h,
                "spp": spp,
            }
    return {
        "cycles": settings,
        "cases": cases,
        "common": common,
        "switches": flags,
        "rev": "2c3152e",
        "binary_sha256": digest(binary),
    }


def run_neo(stage, scene, seed, label, *, switches=None, program=binary):
    target = stage / label
    target.mkdir(exist_ok=True)
    key = f"{scene}_{seed}"
    dest = target / key
    dest.mkdir(exist_ok=True)
    log = dest / "gpu.log"
    raw = dest / "linear.f32"
    env = {
        **os.environ,
        **common,
        **(flags[label] if switches is None else switches),
        "SEED": str(seed),
        "BENCH_DUMP_LINEAR": str(raw),
    }
    cmd = [
        str(program),
        "still",
        str(work / "scenes" / (scene + ".nb")),
        str(w),
        str(h),
        str(spp),
        "4",
        str(dest),
    ]
    data = mb.run_child(cmd, env, log)
    (r,) = [json.loads(x) for x in data.splitlines() if x.startswith("{")]
    assert (r["device"], r["denoiser"], r["spp"], r["seed"]) == (
        "metal",
        "oidn-quality-metal",
        spp,
        seed,
    ), r
    assert r["warm_ms"] > 0 and len(r["ms"]) == 3 and raw.stat().st_size == w * h * 12
    assert "region denoise failed" not in data
    assert data.count("backoff=true") >= 4 and "Metal retry" not in data
    assert "batch 1, adapt" in data
    r.update(
        queued=data.count("oidn[metal]: queued"),
        precomputed=data.count("prepared reference layer means"),
        bands=data.count("oidn region"),
        file_sha256=digest(raw),
    )
    (dest / "actual.json").write_text(json.dumps(r, indent=2))
    print(
        label,
        key,
        r["warm_ms"],
        r["denoise_ms"],
        r["drift"],
        r["queued"],
        r["precomputed"],
        flush=True,
    )


def profile(stage):
    # Diagnostic-only command boundaries, excluded from end-to-end timing.
    # Four samples suffice to locate the dominant stage; no high-spp replay.
    for scene in subjects:
        for label in ("core", "queued"):
            folder = stage / "passes" / scene / label
            folder.mkdir(exist_ok=True, parents=True)
            cfg = {
                **os.environ,
                **common,
                **flags[label],
                "SEED": str(seeds[0]),
                "NB_PROFILE_PASSES": "1",
                "DENOISE": "0",
            }
            args = [
                str(binary),
                "still",
                str(work / "scenes" / (scene + ".nb")),
                str(w),
                str(h),
                "4",
                "4",
                str(folder),
            ]
            data = mb.run_child(args, cfg, folder / "gpu.log")
            assert (
                data.count("backoff=true") >= 4
                and data.count("WF isolated passes") == 4
            )
            (row,) = [
                json.loads(line) for line in data.splitlines() if line.startswith("{")
            ]
            assert (row["device"], row["spp"], row["denoiser"]) == ("metal", 4, "none")
            (folder / "actual.json").write_text(json.dumps(row))


def main():
    root = Path(sys.argv[1]).resolve()
    stage = root / "round56"
    stage.mkdir(exist_ok=True)
    script = stage / "products_metal.py"
    if sys.argv[2] == "worker":
        mb.locked()
        label = sys.argv[3]
        if label == "cycles":
            assert script.read_text() == blender_script()
            d = stage / "cycles"
            mb.run_child(
                [
                    mb.BLENDER,
                    "--background",
                    "--factory-startup",
                    "--python-exit-code",
                    "2",
                    "--python",
                    str(script),
                    "--",
                    str(d / "plan.json"),
                ],
                os.environ,
                d / "blender.log",
            )
            assert len(json.loads((d / "actual.json").read_text())) == len(seeds) * len(
                subjects
            )
        else:
            for variant, selected in groups[label]:
                for seed in selected:
                    for scene in subjects:
                        run_neo(stage, scene, seed, variant)
            if label == "ablations":
                profile(stage)
    elif sys.argv[2] == "run":
        cfg = config(root)
        d = stage / "cycles"
        d.mkdir(exist_ok=True)
        f = d / "plan.json"
        if not f.exists():
            f.write_text(json.dumps(cfg, indent=2))
            script.write_text(blender_script())
        old = json.loads(f.read_text())
        # Cycles measurements are independent of the Neo executable.
        # Keep the original plan and validate the transport and scenes.
        assert all(cfg[k] == old[k] for k in ["cycles", "cases"])
        assert script.read_text() == blender_script()
        neo = stage / "neo-plan.json"
        if not neo.exists():
            neo.write_text(json.dumps(cfg, indent=2))
        assert json.loads(neo.read_text()) == cfg
        for label in sys.argv[3:]:
            assert label in groups
            if not (stage / label / "lease.json").exists():
                mb.batch(stage / label, str(root), "worker", label)
    else:
        raise ValueError(sys.argv[2])


if __name__ == "__main__":
    main()
