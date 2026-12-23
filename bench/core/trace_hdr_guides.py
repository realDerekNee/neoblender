"""Swap only Neo guide inputs. Never use Cycles data for rendering or selection masks."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as film
from paired_pacing import save
from product_linear import image
from trace_raw_neo import replace


def probe(src):
    assert src == film.BUILD / "crates/neoblender-render/src"
    p = src / "pathtracer.rs"
    s = p.read_text()
    assert s.count("v.min(4.0)") == 5
    s = s.replace("v.min(4.0)", "v.min(65504.0)")
    s = s.replace(
        "le[0].min(4.0), le[1].min(4.0), le[2].min(4.0)",
        "le[0].min(65504.0), le[1].min(65504.0), le[2].min(65504.0)",
    )
    # In the ROI probe, expose both the integrated path guide and the ideal guide.
    s = replace(
        s,
        "if has_ideal_guide {\n                    if let Some((ga, gn)) = cpu_ideal_guide(ctx, &cam,",
        """if has_ideal_guide && std::env::var_os("INTEGRATED").is_none() {
                    if let Some((ga, gn)) = cpu_ideal_guide(ctx, &cam,""",
    )
    p.write_text(s)
    ex = src.parent / "examples"
    r = (ex / "gpu_bench.rs").read_text()
    r = replace(
        r,
        "neoblender_render::prepare_persistent();",
        "assert!(device==neoblender_render::RenderDevice::Cpu && !denoise);",
    )
    r = replace(
        r,
        "samples: spp,",
        "samples: spp,\n                    window: Some(neoblender_render::PixelRect {x:512,y:192,w:256,h:416}),",
    )
    (ex / "guide_neo.rs").write_text(r)
    p = src / "oidn.rs"
    s = p.read_text().replace("for warm in [true, false] {", "for warm in [false] {")
    s = replace(
        s,
        "for &(label, crop, q, g) in arms {",
        """for &(label, crop, q, g) in arms {
        if label!="albedo" && label!="packed" { continue; }""",
    )
    p.write_text(s)


def read(path, h, w):
    return np.fromfile(path, "<f4", offset=8).reshape(3, h, w, 3)


def render(root):
    d = root / "round84/hdr"
    d.mkdir(exist_ok=True)
    film.BUILD = pm.work / "guide-84"
    film.SRC = pm.work / "source-v83"
    if not film.BUILD.exists():
        shutil.copytree(film.SRC, film.BUILD)
    filt = film.prepare(instrument=probe)
    tracer = film.build("guide_neo")
    scene = pm.work / "scenes/perfume_glass.nb"
    rows = []
    for seed in pm.seeds:
        dest = d / str(seed)
        dest.mkdir(exist_ok=True)
        base = root / f"round78/cpu/perfume_glass_{seed}/raw.aov"
        src = read(base, 720, 1280)
        sl = np.s_[192:608, 512:768]
        pics = {}
        for tag in ["integrated", "ideal"]:
            file = dest / f"{tag}.aov"
            env = {**film.ENV, "SEED": str(seed), "NB_DUMP_AOV": str(dest / tag)}
            if tag == "integrated":
                env["INTEGRATED"] = "1"
            if not file.exists():
                proc = subprocess.run(
                    [
                        tracer,
                        "still",
                        scene,
                        "1280",
                        "720",
                        "128" if tag == "integrated" else "1",
                        "1",
                        dest,
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert json.loads(proc.stdout.splitlines()[-1])["device"] == "cpu"
            pics[tag] = read(file, 416, 256)
        assert np.array_equal(pics["integrated"][0], src[0][sl])
        ref = image(
            root / f"round68/cycles/perfume_glass_{seed}.f32", 1280, 720
        ).astype(float)
        for name in [
            "base",
            "ideal",
            "integrated",
            "ideal_albedo",
            "integrated_albedo",
            "path_rgb",
            "path_weak",
        ]:
            inp = src.copy()
            if name in ("path_rgb", "path_weak"):
                # Diagnostic only. Use radiance as a proxy for an ideal transmitted emitter pass.
                inp[1][sl] = inp[0][sl]
                if name == "path_weak":
                    inp[2][sl] *= 0.01
            elif name != "base":
                tag = name.split("_")[0]
                inp[1][sl] = pics[tag][1]
                if not name.endswith("_albedo"):
                    inp[2][sl] = pics[tag][2]
            assert np.array_equal(src[0], inp[0])
            with (dest / "raw.aov").open("wb") as f:
                f.write(np.array([1280, 720], dtype="<u4").tobytes())
                inp.tofile(f)
            for label in ["albedo", "packed"]:
                subprocess.run(
                    [filt, dest, dest, str(label == "albedo").lower(), "true"],
                    env=film.ENV,
                    check=True,
                    capture_output=True,
                )
                x = image(dest / (label + ".f32"), 1280, 720).astype(float)
                delta = x - ref

                def e(q, delta=delta, ref=ref):
                    return 100 * np.sqrt(np.mean(delta[q] ** 2) / np.mean(ref[q] ** 2))

                rows.append(
                    {
                        "seed": seed,
                        "mode": name,
                        "policy": label,
                        "linear": e(...),
                        "energy": 100 * delta.mean() / ref.mean(),
                        "bottom": e(np.s_[452:598, 536:752]),
                        "strip": e(np.s_[211:325, 558:766]),
                    }
                )
                if label == "albedo":
                    print(
                        seed,
                        name,
                        *[round(rows[-1][k], 3) for k in ["linear", "bottom", "strip"]],
                        flush=True,
                    )
            save(d / "survey.csv", rows)


if __name__ == "__main__":
    render(Path(sys.argv[1]).resolve())
