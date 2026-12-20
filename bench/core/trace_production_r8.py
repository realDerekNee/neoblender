"""Reproduce prepared scenes with the complete integration loader and the R8 port.
The separated core checkout does not implement the prepared-scene interface.
Use an isolated archive, never write to the integration worktree.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import metal_batch as mb
import numpy as np
import product_metal as pm
import trace_cpu_film as cpu
from product_linear import load
from trace_breakdown import dump
from trace_schedule import swap

REV = "c02cd7cd91e287576bc0feeba20f3a5440dadf75"
PORT = [
    "f778c8fd385ad6d684da1f477bdaa2dfe244ed91",
    "e9035d84ac7a1d050ab25ff3e984203481642a89",
]
BUILD = pm.work / "production-r8"
LOCAL = pm.work / "prepared-149"
PROGRAM = LOCAL / "production"
SCENES = ("classroom", "monster")
SEEDS = (42, 1877, 37447)
WIDTH = {"classroom": 640, "monster": 360}
ENV = {
    "NB_RENDER_CORE": "1",
    "NB_BENCH_STOP_ON_RESET": "1",
    "NB_DEBUG": "1",
    "NB_CORE_BANDS": "bounded",
    "NB_STILL_SUN": "split",
    "NB_STILL_GLOBAL_LIGHTS": "auto",
    "NB_ADAPTIVE": "0",
    "NB_PHYSICS_REFERENCE": "0",
    "NB_FILTER_GLOSSY": "1",
    "NB_CLAMP_INDIRECT": "1",
    "RAYON_NUM_THREADS": "5",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "3",
}


def extract():
    BUILD.mkdir()
    archive = subprocess.check_output(
        ["git", "archive", REV, "Cargo.toml", "Cargo.lock", "crates"]
    )
    subprocess.run(["tar", "-xf", "-", "-C", BUILD], input=archive, check=True)
    patch = subprocess.check_output(["git", "diff", "-U1", *PORT, "--", "crates"])
    subprocess.run(
        ["git", "apply", "--directory=" + str(BUILD.relative_to(Path.cwd()))],
        input=patch,
        check=True,
    )


def build():
    LOCAL.mkdir()
    lib = BUILD / "crates/neoblender-render"
    host = lib / "src/metal_pt.rs"
    swap(host, "(path_log.is_none() && stage.is_none()).then", "false.then")
    swap(
        host,
        '        let mut src = format!(\n            "#define NB_REF',
        """        let late=std::env::var("CORE_COMPARE_RR").unwrap()=="late";
        eprintln!("benchmark early_termination={}",!late);
        let pinned = if late {format!("#define NB_LATE_SURFACE_RR 1\\n{pinned}")} else {pinned};
        let mut src = format!(
            "#define NB_REF""",
    )
    swap(
        lib / "src/pathtracer.rs",
        "    (to_image(opts, w, h, &final_hdr), stats)",
        """    if let Ok(path)=std::env::var("CORE_DIAGNOSTIC_FRAME") {
        for (label, film) in [("linear", &final_hdr),("raw", &color)] {
            let bytes:Vec<u8>=film.iter().flat_map(|p|p.map(f32::to_le_bytes)).flatten().collect();
            std::fs::write(format!("{path}.{label}"),bytes).unwrap();
        }
    }
    (to_image(opts, w, h, &final_hdr), stats)""",
    )
    swap(
        lib / "examples/production.rs",
        "        let (mut im, st) = if",
        """        if i+1==runs {
            unsafe { std::env::set_var("CORE_DIAGNOSTIC_FRAME",out.join(job["tag"].as_str().unwrap())); }
        }
        let (mut im, st) = if""",
    )
    compile_archive()


def compile_archive():
    # c02 moved the packet selector to slot 10. R8 uses slot 10 for
    # flat_lights, leaving the last word (11) for the packet selector.
    lib = BUILD / "crates/neoblender-render/src"
    swap(lib / "metal_pt.rs", "params.transport.padding[0]", "params.transport.padding")
    swap(lib / "metal_pt.metal", "P.transport.pad0", "P.transport.pad1")
    cpu.BUILD = BUILD
    shutil.copy2(cpu.build("production"), PROGRAM)


def inputs(root, source):
    for k in SCENES:
        src = source / k / "int11"
        dst = LOCAL / k
        dst.mkdir(exist_ok=True)
        record = load(root / f"round141/{k}_input.json")
        assert (
            not record["diagnostic_skip_height"]
            and not record["diagnostic_disable_mirror"]
        )
        for f, h in record["files"].items():
            assert Path(f).name == f and pm.digest(src / f) == h, (k, f)
            shutil.copyfile(src / f, dst / f)
        scene = load(dst / "scene.json")
        assert (
            scene["width"] == WIDTH[k] * 3
            and scene["height"] == 1080
            and scene["use_light_tree"] is False
        )
        dump(dst / "scene.json", scene | {"width": WIDTH[k], "height": 360})
        cap = load(src / "cycles_512r.json")
        assert (
            cap["parts"] == 4
            and cap["chunks"] == 16
            and cap["spp"] == 32
            and cap["profile"] == "scene"
            and cap["controls"] == scene["limits"]["clamp"] + [scene["limits"]["blur"]]
        )
        assert len(cap["linear_sha256"]) == 4
        chunks = [load(src / f"cycles_512r.p{i}.json") for i in range(cap["parts"])]
        assert [s for r in chunks for s in r["seeds"]] == cap["seeds"]
        assert len(set(cap["seeds"])) == cap["chunks"]
        assert all(
            r["chunks"] == len(r["seeds"]) == 4 and r["spp"] == 32 for r in chunks
        )
        for i, expected in enumerate(cap["linear_sha256"]):
            f = src / f"cycles_512r.{i}.linear"
            assert pm.digest(f) == expected
            # Blender's image buffer is bottom-up. Each shard contains a
            # sum of 4 equally weighted raw 32-sample, four-channel films.
            a = np.memmap(f, mode="r", dtype="<f8", shape=(1080, WIDTH[k] * 3, 4))[
                ::-1, :, :3
            ]
            assert np.allclose(
                np.memmap(f, mode="r", dtype="<f8").reshape(-1, 4)[:, 3],
                chunks[i]["chunks"],
            )
            ref = a.reshape(360, 3, WIDTH[k], 3, 3).mean((1, 3)) / chunks[i]["chunks"]
            assert np.isfinite(ref).all()
            ref.astype("<f4").tofile(dst / f"truth_{i}.f32")
        dump(dst / "reference.json", cap)
        dump(dst / "shards.json", chunks)


def plan(root, n):
    jobs = []
    for k in SCENES:
        out = LOCAL / k
        for i, s in enumerate(SEEDS):
            for phase in (
                ["early", "late"]
                if (i + SCENES.index(k)) % 2 == 0
                else ["late", "early"]
            ):
                tag = f"r{n}_{phase}_{s}"
                spec = {
                    "name": k,
                    "tag": tag,
                    "out": str(out),
                    "height": 360,
                    "spp": 32,
                    "seed": s,
                    "runs": 5,
                    "ref": False,
                    "profile": "scene",
                    "smooth_falloff": True,
                    "sun_sampling": "split",
                    "light_sampling": "auto",
                    "chunks": 1,
                    "part": 0,
                    "parts": 1,
                }
                jobs.append(
                    {
                        "job": spec,
                        "phase": phase,
                        "input": pm.digest(out / "scene.json"),
                    }
                )
    return {
        "build": REV,
        "port": PORT,
        "program": pm.digest(PROGRAM),
        "shader": pm.digest(BUILD / "crates/neoblender-render/src/metal_pt.metal"),
        "env": ENV,
        "jobs": jobs,
    }


def run(root, n, action):
    d = root / f"round{n}"
    data = plan(root, n)
    if action == "run":
        assert (d / "PLAN.md").exists() and not (d / "batch.json").exists()
        dump(d / "batch.json", data)
        mb.quiet.MAX_JOB_SECONDS = 300
        mb.batch(d, str(root), str(n), "worker")
        return
    assert action == "worker" and data == load(d / "batch.json")
    mb.locked()
    for rec in data["jobs"]:
        j = rec["job"]
        k, phase, tag = j["name"], rec["phase"], j["tag"]
        print(k, tag, flush=True)
        env = {**os.environ, **data["env"], "CORE_COMPARE_RR": phase}
        folder = d / k / tag
        folder.mkdir(parents=True)
        log = mb.run_child([str(PROGRAM), json.dumps(j)], env, folder / "gpu.log")
        assert (
            "benchmark early_termination=" + ("true" if phase == "early" else "false")
            in log
        )
        (r,) = [json.loads(x[7:]) for x in log.splitlines() if x.startswith("RESULT ")]
        assert (
            r["device"] == "metal"
            and (r["width"], r["height"]) == (WIDTH[k], 360)
            and r["seeds"] == [j["seed"]] * j["runs"]
        )
        assert r["applied_profile"] == j["profile"] and "Metal retry" not in log
        assert r["controls"] == load(LOCAL / k / "reference.json")["controls"]
        limits = re.findall(
            r"ray limits traversal=(\d+) shadow=(\d+) bounce=(\d+)", log
        )
        assert all(x == ("0", "0", "0") for x in limits)
        for ext in ("linear", "raw", "png"):
            p = LOCAL / k / f"{tag}.{ext}"
            if ext != "png":
                assert (
                    p.stat().st_size == WIDTH[k] * 360 * 12
                    and np.isfinite(np.fromfile(p, "<f4")).all()
                )
            r[ext] = pm.digest(p)
        dump(folder / "actual.json", r)
        print(k, tag, r["trace_ms"][1:-1], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        if not BUILD.exists():
            extract()
        build()
    elif sys.argv[1] == "inputs":
        inputs(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
    else:
        run(Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3])
