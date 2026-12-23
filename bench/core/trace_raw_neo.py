"""CPU-only tagged estimator. Edit a diagnostic copy, never the production backend."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import product_metal as pm
import trace_cpu_film as film
from trace_breakdown import dump


def replace(src, key, value):
    assert src.count(key) == 1, key
    return src.replace(key, value)


def instrument(build):
    path = build / "crates/neoblender-render/src/pathtracer.rs"
    src = path.read_text()
    # First surface (including table), then first glass encountered. Record second
    # attribution in the space normally occupied by the unused conditional guides.
    src = replace(
        src,
        "branch: GlassBranch,\n}",
        "branch: GlassBranch,\n    glass: GlassBranch,\n    tagged:[[f32;3];3],\n}",
    )
    base = "add_clamped(&mut split.color[branch as usize], c, bounce);"
    src = replace(
        src,
        base,
        base
        + "\n        add_clamped(&mut split.tagged[split.glass as usize], c, bounce);",
    )
    src = replace(
        src,
        "self.lum2[k] += l * l;",
        "self.lum2[k] += l * l;\n            self.albedo[k] = add(self.albedo[k], split.tagged[k]);",
    )
    src = replace(src, "self.albedo[k] = add(self.albedo[k], path.albedo);", "")
    src = replace(
        src,
        "self.albedo[k] = scale(self.albedo[k], g);",
        "self.albedo[k] = scale(self.albedo[k], inv);",
    )
    src = replace(
        src, 'bytes.extend_from_slice(b"NBG1");', 'bytes.extend_from_slice(b"NBR2");'
    )
    # For a NEE connection, attribute the sampled direction and restore before continuation.
    src = replace(
        src,
        "split.branch.at_hit(\n                                    camera_ray,\n                                    mi.m.transmission > WEIGHT_CUTOFF,",
        "split.branch.at_hit(\n                                    camera_ray,\n                                    true,",
    )
    key = "add_path_contribution::<SPLIT>(&mut out, branch, split, c, bounce as i32);"
    src = replace(
        src,
        key,
        """let prev = split.glass;
                            if SPLIT {
                                split.glass = prev.at_hit(matches!(prev, GlassBranch::Other),
                                    mi.m.transmission > WEIGHT_CUTOFF, dot(ng, ls.dir) < 0.0);
                            }
                            """
        + key
        + """
                            split.glass = prev;""",
    )
    key = """split.branch = split.branch.at_hit(
                camera_ray,
                mi.m.transmission > WEIGHT_CUTOFF,"""
    src = replace(
        src,
        key,
        """split.glass = split.glass.at_hit(matches!(split.glass, GlassBranch::Other),
                mi.m.transmission > WEIGHT_CUTOFF,
                matches!(label, Label::Transmit | Label::Refract | Label::StraightThrough));
            split.branch = split.branch.at_hit(
                camera_ray,
                true,""",
    )
    path.write_text(src)
    example = build / "crates/neoblender-render/examples"
    bench = (example / "gpu_bench.rs").read_text()
    bench = replace(
        bench,
        "neoblender_render::prepare_persistent();",
        'assert!(device==neoblender_render::RenderDevice::Cpu && !denoise && mode=="still");',
    )
    bench = replace(
        bench,
        "samples: spp,",
        "samples: spp,\n                    window: Some(neoblender_render::PixelRect {x:512,y:192,w:256,h:416}),",
    )
    (example / "raw_neo.rs").write_text(bench)


def run(root, n=84, version="v83", seeds=pm.seeds, spp=512):
    folder = root / f"round{n}/neo"
    folder.mkdir(exist_ok=True, parents=True)
    spec = json.loads((root / "round70/cycles/plan.json").read_text())
    scene = pm.work / "scenes/perfume_glass.nb"
    assert pm.digest(scene) == spec["cases"]["perfume_glass_233"]["sha256"]
    film.BUILD = pm.work / f"diag-{n}"
    if not film.BUILD.exists():
        shutil.copytree(pm.work / f"source-{version}", film.BUILD)
        instrument(film.BUILD)
    exe = film.build("raw_neo")
    for seed in seeds:
        d = folder / str(seed)
        d.mkdir()
        env = {
            **film.ENV,
            "SEED": str(seed),
            "NB_DUMP_AOV": str(d / "raw"),
            "NB_GLASS_SPLIT": str(d / "split"),
        }
        proc = subprocess.run(
            [exe, "still", scene, "1280", "720", str(spp), "1", d],
            env=env,
            capture_output=True,
            text=True,
            timeout=560,
            check=False,
        )
        (d / "render.log").write_text(proc.stderr)
        proc.check_returncode()
        r = json.loads(proc.stdout.splitlines()[-1])
        assert r["device"] == "cpu" and r["denoiser"] == "none"
        raw = d / "raw.aov"
        split = d / "split.glass.aov"
        assert (
            raw.stat().st_size == 8 + 36 * 256 * 416
            and split.stat().st_size == 20 + 132 * 256 * 416
        )
        dump(
            d / "film.json",
            {
                "device": "cpu",
                "scene": pm.digest(scene),
                "seed": seed,
                "spp": spp,
                "version": version,
                "exe": pm.digest(exe),
                "raw": pm.digest(raw),
                "split": pm.digest(split),
                "crop": [512, 192, 256, 416],
            },
        )
        print("raw", seed, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
