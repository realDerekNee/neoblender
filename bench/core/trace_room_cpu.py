"""Safety fallback for untimed classroom diagnostics. Disable Metal startup and use CPU OIDN and CPU Cycles."""

import json
import subprocess
import sys
from pathlib import Path

import metal_batch as mb
import trace_cpu_film as cpu
from product_linear import image, load
from product_metal import work
from trace_room import SEEDS, cycles
from trace_room_prepare import SNAP


def cpu_cycles(folder):
    c = folder / "cycles"
    c.mkdir(exist_ok=True, parents=True)
    p = load(folder.parent / "cycles/plan.json")
    p["cycles"]["denoising_use_gpu"] = False
    body = cycles()
    a = body.index("    pref =")
    b = body.index("    s.render.use_persistent_data", a)
    body = (
        body[:a]
        + """    s.cycles.device='CPU'
    devices=['CPU']
    s.render.threads_mode='FIXED'
    s.render.threads=2
"""
        + body[b:]
    )
    body = (
        body[: body.index("    import time")]
        + """    result=bpy.ops.render.render(write_still=True)
    assert result=={'FINISHED'} and s.cycles.device=='CPU' and not s.cycles.denoising_use_gpu
"""
        + body[body.index("    im=bpy.data.images.load") :]
    )
    body = (
        body[: body.index("    records[key]=")]
        + """    records[key]={'evaluated_seed':verify_seed(),'settings':actual,'devices':devices,'version':bpy.app.version_string}
    print('CPU RESULT',key,flush=True)
    plan.with_name('actual.json').write_text(json.dumps(records,indent=2))
"""
    )
    assert "GPU" not in body and "METAL" not in body
    (c / "batch.py").write_text(body)
    (c / "plan.json").write_text(json.dumps(p, indent=2))
    with (c / "blender.log").open("w") as f:
        subprocess.run(
            [
                mb.BLENDER,
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "-t",
                "2",
                "--python-exit-code",
                "2",
                "--python",
                c / "batch.py",
                "--",
                c / "plan.json",
            ],
            env={**cpu.ENV, "OIDN_DEFAULT_DEVICE": "CPU"},
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    actual = load(c / "actual.json")
    assert set(actual) == set(p["cases"])
    for key, v in p["cases"].items():
        assert actual[key]["evaluated_seed"] == v["seed"]
        assert actual[key]["settings"] == {
            **p["cycles"],
            "samples": 128,
            "seed": v["seed"],
        }
        image(c / f"{key}.f32", 640, 360)


def cpu_neo(folder, snap=SNAP):
    folder.mkdir(exist_ok=True, parents=True)
    cpu.BUILD = work / "source-v126"
    example = cpu.BUILD / "crates/neoblender-render/examples/classroom_bench.rs"
    trial = example.with_name("room_cpu.rs")
    content = example.read_text().replace(
        "neoblender_render::prepare_persistent();",
        'assert!(device==neoblender_render::RenderDevice::Cpu && mode=="still");',
    )
    assert "prepare_persistent(" not in content
    trial.write_text(content)
    exe = cpu.build("room_cpu")
    for s in SEEDS:
        d = folder / f"s{s}"
        d.mkdir(exist_ok=True)
        opts = {
            **cpu.ENV,
            "NB_RENDER_CORE": "1",
            "NB_DENOISER": "quality",
            "DENOISE": "1",
            "NB_DEBUG": "1",
            "NB_ADAPTIVE": "0.085",
            "NB_ADAPTIVE_MIN": "1",
            "NB_CORE_CHECK_EARLY": "1",
            "NB_PHYSICS_REFERENCE": "1",
            "OIDN_DEFAULT_DEVICE": "CPU",
            "NB_OIDN_DEVICE": "cpu",
            "SEED": str(s),
            "BENCH_DUMP_LINEAR": str(d / "linear.f32"),
        }
        with (d / "cpu.log").open("w") as f:
            subprocess.run(
                [exe, "still", snap, "640", "360", "80", "1", d],
                env=opts,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
        data = (d / "cpu.log").read_text()
        result = json.loads(next(x for x in data.splitlines() if x.startswith("{")))
        assert result["device"] == "cpu" and "metal" not in result["denoiser"].lower()
        image(d / "linear.f32", 640, 360)
        print(s, result["device"], result["denoiser"], flush=True)


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve() / "round126" / "cpu"
    if sys.argv[2] == "axes":
        import shutil

        from trace_room_axes import snapshot

        src = snapshot(SNAP)
        shutil.copy2(src / "axes.json", dest / "axes.json")
        cpu_neo(dest / "axes", src)
    else:
        {"cycles": cpu_cycles, "neo": cpu_neo}[sys.argv[2]](dest)
