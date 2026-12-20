"""Measure the classroom after the evaluated scene is loaded, using the same paired still timer."""

import json
import os
import re
import shutil
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_adaptive as ta
import trace_cycles as tc
import trace_gate as gate
import trace_stable as stable
from product_linear import load
from trace_breakdown import HITS, dump
from trace_room_prepare import BLEND, BRIDGE, EXE, REV, SNAP

SEEDS = (16319, 37447, 57163)


def pin_seed(body):
    needle = "    actual={k:getattr(s.cycles,k) for k in settings}"
    assert body.count(needle) == 1
    return body.replace(
        needle,
        """    ad=s.animation_data
    if ad:
        curves=list(ad.drivers)
        if ad.action:
            for layer in ad.action.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        curves.extend(bag.fcurves)
        for curve in curves:
            if curve.data_path=='cycles.seed':
                print('Muting cycles.seed animation in memory',flush=True)
                curve.mute=True
    s.frame_set(s.frame_start)
    s.cycles.seed=v['seed']
    s.frame_set(s.frame_start)
    def verify_seed():
        evaluated=s.evaluated_get(bpy.context.evaluated_depsgraph_get())
        assert not evaluated.cycles.use_animated_seed and evaluated.cycles.seed==v['seed'], (evaluated.cycles.seed,v['seed'])
        return evaluated.cycles.seed
    verify_seed()
"""
        + needle,
    )


def cycles():
    # The demo ships with its own compositor. Compare the raw scene-linear
    # Combined pass on both sides, not exposure or compositor effects.
    return pin_seed(pm.blender_script()).replace(
        "    s.render.use_border=False",
        """    s.render.use_border=False
    s.render.use_sequencer=s.render.use_compositing=s.render.film_transparent=False
    assert s.frame_current==1 and abs(s.camera.data.lens-25)<1e-5
    s.view_settings.view_transform='AgX'
    s.view_settings.exposure=0
    s.view_settings.look='None'
    s.view_settings.gamma=1
    s.view_settings.use_curve_mapping=False""",
    )


def plan(root):
    sc = load(SNAP / "scene.json")
    assert (sc["frame"], sc["width"], sc["height"], sc["triangles"]) == (
        1,
        640,
        360,
        1252122,
    )
    assert sc["exposure"] == 0 and sc["shift"] == [0, 0]
    opt = dict(stable.config(root, 125)[3])["ref80e085"]
    flags = {**pm.common, **opt, "NB_CORE_BANDS": "bounded"}
    stamp = {
        p.name: pm.digest(p)
        for p in sorted(SNAP.iterdir())
        if p.is_file() and not p.name.startswith("tiles")
    }
    settings = load(SNAP / "cycles.json")
    assert (
        settings == ta.config(root)["cycles"]
        and flags["NB_CORE_PACED"] == flags["BENCH_REQUIRE_GPU"] == "1"
    )
    blend = {
        "blend": str(BLEND),
        "sha256": pm.digest(BLEND),
        "w": 640,
        "h": 360,
        "spp": 128,
    }
    return {
        "snapshot": REV,
        "sha256": pm.digest(EXE),
        "loader": BRIDGE,
        "flags": flags,
        "files": stamp,
        "seeds": list(SEEDS),
        "spp": 80,
    }, {
        "cycles": settings,
        "cases": {f"classroom_{s}": {**blend, "seed": s} for s in SEEDS},
    }


def check(folder, s):
    data = (folder / "gpu.log").read_text()
    assert not mb.quiet.discard_reason(data) and "Metal retry" not in data
    (r,) = [json.loads(x) for x in data.splitlines() if x.startswith("{")]
    assert (
        r["w"],
        r["h"],
        r["device"],
        r["seed"],
        r["spp"],
        r["denoise"],
        r["drift"],
    ) == (640, 360, "metal", s, 80, True, 0)
    assert len(r["ms"]) == len(r["trace"]) == len(r["den"]) == 3
    assert re.findall(HITS, data) == [("0", "0", "0")] * 4
    assert data.count("backoff=true") == 4 and data.count("hb: metal pso") == 4
    rows = re.findall(
        r"texture bands=(\d+) max_paths=(\d+) max_ms=([.\d]+) compact=(\w+)", data
    )
    assert len(rows) == 4 and all(
        0 < int(k) <= 16384 and 0 < float(t) <= 12 and y == "true"
        for _, k, t, y in rows
    )
    r["bounds"] = rows
    r["hash"] = pm.digest(folder / "linear.f32")
    assert (folder / "linear.f32").stat().st_size == 640 * 360 * 12
    r["checks"] = []
    r["gpu"] = []
    r["gaps"] = []
    for f in data.split("hb: metal pso")[2:]:
        r["checks"].append(re.findall(r"nb: active (\d+)/230400 after (\d+)", f))
        r["gpu"].append(float(re.search(r"hb: gpu kernel\s+([.\d]+)", f)[1]))
        r["gaps"].append(int(re.search(r"trace idle gaps=(\d+)", f)[1]))
    assert r["checks"][0] == r["checks"][1] == r["checks"][2]
    return json.loads(json.dumps(r))


def main(root, op, n):
    assert gate.R7 and n == 126
    d = root / f"round{n}"
    c = d / "cycles"
    native = root / "physics-r7" / REV
    batch, spec = plan(root)
    if op == "run":
        assert (d / "PLAN.md").is_file() and not (native / "lease.json").exists()
        c.mkdir()
        dump(d / "batch.json", batch)
        dump(c / "plan.json", spec)
        (c / "cycles128.py").write_text(cycles())
        mb.quiet.MAX_JOB_SECONDS = 270
        mb.batch(d, str(root), "worker", str(n), "--r7")
        shutil.copyfile(d / "lease.json", native / "lease.json")
        gate.main(root, "score", REV)
        return
    assert op == "worker"
    mb.locked()
    assert (
        load(d / "batch.json") == batch
        and load(c / "plan.json") == spec
        and (c / "cycles128.py").read_text() == cycles()
    )
    here = Path.cwd()
    try:
        gate.main(root, "worker", REV)
    finally:
        os.chdir(here)
    unit = EXE.with_name("metal_budget_tests")
    tests = mb.run_child(
        [
            str(unit),
            "--ignored",
            "--test-threads=1",
            "core_metal_budget_masks",
            "core_metal_focus_guards",
            "core_metal_plane_proximity",
        ],
        {**os.environ, "NB_CORE_PACED": "1"},
        d / "masks.log",
    )
    assert "test result: ok. 3 passed; 0 failed;" in tests
    mb.run_child(
        [
            mb.BLENDER,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "2",
            "--python",
            str(c / "cycles128.py"),
            "--",
            str(c / "plan.json"),
        ],
        os.environ,
        c / "blender.log",
    )
    tc.verify(c, spec)
    for s in SEEDS:
        path = d / f"s{s}"
        path.mkdir()
        env = {
            **os.environ,
            **batch["flags"],
            "SEED": str(s),
            "BENCH_DUMP_LINEAR": str(path / "linear.f32"),
        }
        cmd = [str(EXE), "still", str(SNAP), "640", "360", "80", "4", str(path)]
        dump(
            path / "plan.json",
            {"cmd": cmd, "seed": s, "sha256": batch["sha256"], "flags": batch["flags"]},
        )
        mb.run_child(cmd, env, path / "gpu.log")
        r = check(path, s)
        dump(path / "actual.json", r)
        print(s, r["ms"], r["bounds"][-1], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
