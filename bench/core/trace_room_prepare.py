"""Prepare a read-only classroom comparison, using the repository's CC0 demo bridge."""

import json
import subprocess as sp
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
from PIL import Image

BRIDGE = "fd4b6704"
BLEND = Path("../nb-first-frame/target/scenes/classroom/classroom.blend").resolve()
WORK = pm.work / "room126"
SNAP = WORK / "classroom"
EXE = pm.work / "v126/classroom_bench"
REV = "2388aa598e80"


def source(name):
    return sp.check_output(["git", "show", BRIDGE + ":" + name], text=True)


def compile_reader():
    # Only change how the Studio test harness receives its input. Retain
    # the current kernel, timer, warmup, linear capture and GPU-only check.
    src = pm.work / "source-v126"
    lib = src / "crates/neoblender-render"
    for name in (
        "metal_pt.rs",
        "metal_pt.metal",
        "metal_still.rs",
        "pathtracer/transport.rs",
    ):
        assert (lib / "src" / name).read_text() == sp.check_output(
            ["git", "show", f"{REV}:crates/neoblender-render/src/{name}"], text=True
        )
    loader = source("crates/neoblender-render/examples/production.rs").split(
        "#[cfg(not"
    )[0]
    loader = (
        loader.replace("use neoblender_render::{PathTraceOptions, RenderDevice};", "")
        .replace("EvaluatedFrame, ", "")
        .replace("{json, Value}", "Value")
        .replace(", time::Instant", "")
    )
    loader = loader.replace("fn load(", "pub fn load(").replace(
        "fn read_json(", "pub fn read_json("
    )
    raw = (lib / "examples/gpu_bench.rs").read_text()
    a = raw.index("    let src = std::fs::read_to_string(path)")
    b = raw.index("    neoblender_render::prepare_persistent();", a)
    raw = (
        raw[:a]
        + """    let root=Path::new(path);
    let spec=bridge::read_json(&root.join("scene.json"));
    let mut loaded=bridge::load(root,&spec);
    loaded.cycles=Some(serde_json::from_value(bridge::read_json(&root.join("cycles.json"))).unwrap());
    let scene=&loaded;
    let eval_ms=t_eval.elapsed().as_secs_f64()*1000.;
    if mode=="inspect" {
        println!("CC0 {} meshes {} lights {} materials",scene.meshes.len(),scene.lights.len(),scene.materials.len());
        return;
    }
"""
        + raw[b:]
    )
    raw = raw.replace(
        "let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);",
        "let ev = neoblender_ir::EvaluatedFrame::default();",
    )
    raw = raw.replace(
        "                    samples: spp,",
        '                    samples: spp,\n                    exposure: spec["exposure"].as_f64().unwrap() as f32,\n                    max_bounces: 12,',
        1,
    )
    assert "session." not in raw
    (lib / "examples/classroom_bench.rs").write_text(
        raw + "\nmod bridge {\n" + loader + "\n}\n"
    )
    sp.run(
        [
            "cargo",
            "build",
            "-j",
            "2",
            "--release",
            "--offline",
            "--manifest-path",
            src / "Cargo.toml",
            "--target-dir",
            pm.work / "build",
            "-p",
            "neoblender-render",
            "--example",
            "classroom_bench",
        ],
        check=True,
    )
    import shutil

    shutil.copy2(pm.work / "build/release/examples/classroom_bench", EXE)


def capture(root):
    # Evaluated render graph + CPU-only UV/world baking. No timed work.
    SNAP.mkdir(parents=True)
    p = WORK / "bench/production"
    p.mkdir(parents=True)
    for f in ("capture.py", "config.py", "materials.py", "../../interop/web/portal.py"):
        name = (
            "interop/web/portal.py" if f.startswith("..") else "bench/production/" + f
        )
        target = WORK / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(source(name))
    assert 'sc.cycles.device = "CPU"' in (p / "materials.py").read_text()
    assert BLEND.is_file()
    cmd = [
        mb.BLENDER,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        BLEND,
        "--python-exit-code",
        "2",
        "--python",
        p / "capture.py",
        "--",
        json.dumps({"height": 360, "out": str(SNAP)}),
    ]
    with (WORK / "capture.log").open("w") as f:
        sp.run(cmd, check=True, stdout=f, stderr=sp.STDOUT)
    spec = json.loads((SNAP / "scene.json").read_text())
    assert (spec["width"], spec["height"], spec["frame"]) == (640, 360, 1)
    assert spec["triangles"] > 1_000_000 and spec["tiles"] > 0
    for i in range(spec["tiles"]):
        with Image.open(SNAP / f"tiles{i // 16}.png") as atlas:
            w = atlas.width // 4
            x, y = i % 4 * w, (3 - i // 4 % 4) * w
            atlas.crop((x, y, x + w, y + w)).save(SNAP / f"map{i}.png")
    import trace_adaptive

    settings = trace_adaptive.config(root)["cycles"]
    (SNAP / "cycles.json").write_text(json.dumps(settings, indent=2))
    print(
        "capture", spec["triangles"], spec["tiles"], len(spec["lights"]), spec["camera"]
    )


if __name__ == "__main__":
    if sys.argv[1] == "build":
        compile_reader()
    elif sys.argv[1] == "capture":
        capture(Path(sys.argv[2]).resolve())
    elif sys.argv[1] == "inspect":
        sp.run([EXE, "inspect", SNAP, "640", "360"], check=True)
    else:
        raise ValueError(sys.argv[1])
