"""Full native dependency graphs only. A new FIFO turn can resume at a complete pair."""

import ctypes as ct
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

import metal_batch as mb
import numpy as np
from trace_common161 import pool
from trace_holdout_capture import FILES
from trace_port_huge import REV, dump, load, pm
from trace_stripes167 import EXE, HERE, WORK, audit, build, prepare, verify

CAPS = {"spring": 12, "junk": 8}
SEEDS = (69061, 5129, 26713)
FLAGS = {
    "NB_MATERIAL_NODES": "1",
    "NB_PACK_IMAGES": "1",
    "NB_LARGE_ATLAS": "1",
    "NB_CLAMP_INDIRECT": "1",
    "NB_PHYSICS_REFERENCE": "0",
    "NB_BENCH_STOP_ON_RESET": "1",
}
PY = HERE / "bench/huge"
G = 2**30
LIB = ct.CDLL(None)


def draw_id(seed, i, a):
    return f"{seed}{a}" + ("-reverse" if i >= len(SEEDS) else "")


def plan(root, k):
    assert k in CAPS and set(FILES) == set(CAPS)
    data = load(root / f"round153/{k}/capture.json")
    blend = root.parents[1] / ".scene-library/dl" / FILES[k]
    assert data["asset"] == FILES[k] and blend.is_file()
    return {
        "revision": REV,
        "bounded": prepare(root),
        "scene": k,
        "source": str(blend),
        "sha": data["sha"],
        "bytes": blend.stat().st_size,
        "h": 1080,
        "spp": CAPS[k],
        "seeds": list(SEEDS) + list(reversed(SEEDS)),
        "runs": 3,
        "env": FLAGS,
        "sampler": "NB_TRIAL_VECTOR_SUPPORT",
        "scripts": {
            f: pm.digest(PY / f)
            for f in ("instanced.py", "composite.py", "project.py", "plain_output13.py")
        },
        "order": ["AB", "BA"] * 3 if k == "spring" else ["BA", "AB"] * 3,
    }


def monitored(d, cmd, flags, until):
    mb.locked()
    d.mkdir(parents=True, exist_ok=True)
    assert not (d / "run.log").exists()
    argv = list(map(str, cmd))
    env = os.environ | FLAGS | flags
    dump(d / "cmd.json", {"argv": argv, "flags": FLAGS | flags})
    started = time.monotonic()
    peak = 0
    with (
        (d / "run.log").open("x") as log,
        subprocess.Popen(
            argv, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT
        ) as proc,
    ):
        try:
            while proc.poll() is None:
                usage = (ct.c_uint64 * 64)()
                if not LIB.proc_pid_rusage(int(proc.pid), 4, usage):
                    peak = max(peak, usage[9], usage[30])
                if peak > 24 * G or shutil.disk_usage(d).free < 900 * 2**20:
                    raise MemoryError("footprint or free space guard")
                if time.monotonic() > until:
                    raise TimeoutError("turn exhausted")
                try:
                    proc.wait(timeout=0.32)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                mb.quiet.stop_child(proc)
    data = (d / "run.log").read_text()
    mb.locked()
    elapsed = time.monotonic() - started
    dump(d / "stats.json", {"elapsed": elapsed, "peak": peak, "exit": proc.returncode})
    if proc.returncode or mb.quiet.discard_reason(data) or "Metal retry" in data:
        raise RuntimeError(
            f"{d.name} exit {proc.returncode} {mb.quiet.discard_reason(data)} {data[-510:]}"
        )
    (result,) = [
        json.loads(x[7:]) for x in data.splitlines() if x.startswith("RESULT ")
    ]
    dump(d / "result.json", result)
    print(d.name, round(elapsed, 2), round(peak / G, 2), flush=True)
    return result


def blender(d, script, request, until):
    return monitored(
        d,
        [
            mb.BLENDER,
            "-b",
            "--factory-startup",
            "-Y",
            "-t",
            "6",
            "--python-exit-code",
            "1",
            "-P",
            PY / f"{script}.py",
            "--",
            json.dumps(request),
        ],
        {},
        until,
    )


def controls(st):
    return [
        [st[k] for k in names]
        for names in (
            (
                "max_bounces",
                "diffuse_bounces",
                "glossy_bounces",
                "transmission_bounces",
            ),
            (
                "transparent_max_bounces",
                "volume_bounces",
                "blur_glossy",
                "filter_width",
            ),
            (
                "sample_clamp_direct",
                "sample_clamp_indirect",
                "caustics_reflective",
                "caustics_refractive",
            ),
        )
    ]


def validate_cycles(p, d, ref=False):
    r = load(d / "result.json")
    st = r["transport"]
    assert (
        st["backend"] == "GPU"
        and st["rt"] == "ON"
        and len(st["devices"]) == 1
        and "Apple M4 Pro" in st["devices"][0]
    )
    assert (
        st["res"][1] == 1080
        and r["version"] == "02f0899d78e3"
        and r["persistent"]
        and r["project_device"] == r["configured"]
    )
    assert [(m["spp"], m["seed"]) for m in r["rows"]] == (
        [(128, 233), (128, 9941)] if ref else [(32, 17431)]
    )
    for m in r["rows"]:
        assert min(m["ms"]) > 0 and m["rgb_sha256"] == pm.digest(
            d / f"{m['spp']}-{m['seed']}.rgb"
        )
    return r


def reference(root, d, p, until):
    # Reuse only complete signed films of this project and this control.
    shared = root.parent / "integrated/r13/huge" / p["scene"]
    for name, sweep in [("cycles", "32:17431:3"), ("ref", "128:233:1,128:9941:1")]:
        if (d / name / "result.json").exists():
            validate_cycles(p, d / name, name == "ref")
            continue
        if (shared / name / "result.json").exists():
            source = load(shared / "input.json")["source"]
            assert source["sha256"] == p["sha"] and source["size"] == p["bytes"]
            before = load(shared / name / "result.json")["result"]
            (d / name).mkdir()
            dump(d / name / "result.json", before)
            for m in before["rows"]:
                file = f"{m['spp']}-{m['seed']}.rgb"
                shutil.copyfile(shared / name / file, d / name / file)
                png = Path(file).with_suffix(".png")
                if (shared / name / png).is_file():
                    shutil.copyfile(shared / name / png, d / name / png)
            dump(
                d / name / "import.json",
                {
                    "origin": str(shared / name),
                    "sha": pm.digest(shared / name / "result.json"),
                    "time_eligible": False,
                },
            )
        else:
            if (shared / name / "run.log").exists():
                log = (shared / name / "run.log").read_text()
                if mb.quiet.discard_reason(log) or "ErrorHang" in log:
                    raise RuntimeError("shared device recovery, no repeat")
            if until - time.monotonic() < 150:
                return
            cfg = {
                "dest": str(d / name),
                "scene": p["scene"],
                "src": p["source"],
                "backend": "cycles",
                "rigs": False,
                "debug": False,
                "compositor": "project",
                "sweep": sweep,
            }
            blender(d / name, "project", cfg, until)
        validate_cycles(p, d / name, name == "ref")
    assert (
        load(d / "ref/result.json")["transport"]
        == load(d / "cycles/result.json")["transport"]
    )

    w, h = load(d / "cycles/result.json")["transport"]["res"]
    pool(d, "common", [d / f"ref/128-{s}.rgb" for s in (233, 9941)], (h, w, 3))


def arm(d, t, work, p, cfg, scene, s, i, a, until):
    folder = d / draw_id(s, i, a)
    folder.mkdir()
    cap = p["spp"]
    runs = p["runs"]
    w, h = scene["width"], scene["height"]
    n = monitored(
        folder / "trace",
        [EXE, work, cap, s, runs, a],
        {"NB_TRIAL_VECTOR_SUPPORT": str(int(a == "B"))},
        until,
    )
    assert (
        n["vector_support"] == (a == "B")
        and n["spp"] == cap
        and n["seed"] == s
        and n["metal_rt"]
        and "Apple M4 Pro" in n["device"]
    )
    assert (
        n["cycles_directional"]
        and [n["width"], n["height"]] == [w, h]
        and not n["border"]
    )
    assert np.array_equal(
        np.array(n["effective_controls"], np.float32),
        np.array(scene["camera"][6:9], np.float32),
    )
    # Device runtime has to report direct path budget and actual command spans.
    bounds = audit(n)
    dump(folder / "limits.json", bounds)
    assert bounds["max_paths"] <= WORK
    films = []
    with tempfile.TemporaryDirectory(dir=work) as output:
        out = Path(output)
        for j in range(runs):
            x = work / f"{a}-{j}.film"
            assert x.stat().st_size == w * h * 48
            x.rename(out / f"{j}.film")
        post = blender(
            folder / "post",
            "composite" if scene["use_graph"] else "plain_output13",
            cfg
            | {
                "compositor": "project",
                "source": str(out),
                "out": str(out),
                "spp": cap,
                "count": runs,
                "width": w,
                "auto_threads": False,
            },
            until,
        )
        assert post["compositor"] == scene["use_graph"]
        if not post["compositor"]:
            assert (
                post["passes"] == [0]
                and post["frame"] == scene["frame"]
                and post["version"] == "02f0899d78e3"
            )
        for j, r in enumerate(post["rows"]):
            films.append(pm.digest(out / f"{j}.film"))
            assert pm.digest(out / f"{j}.rgb") == r["sha"]
        for ext in (".rgb", ".png"):
            f = out / f"{runs - 1}{ext}"
            if f.exists():
                dst = folder / ("final" + ext)
                candidates = sorted(d.glob(f"{s}[AB]*/final{ext}"))
                match = next(
                    (
                        v
                        for v in candidates
                        if v.stat().st_size == f.stat().st_size
                        and pm.digest(f) == pm.digest(v)
                    ),
                    None,
                )
                if match is None:
                    f.rename(dst)
                else:
                    os.link(match, dst)
    total = [
        x + y + z["ms"]
        for x, y, z in zip(n["ms"], n["handoff_ms"], post["rows"], strict=True)
    ]
    assert len(total) == runs and min(total) > 0 and p["order"][i].count(a) == 1
    dump(
        folder / "done.json",
        {
            "scene": p["scene"],
            "ticket": t.name,
            "index": i,
            "seed": s,
            "arm": a,
            "film": films,
            "ms": total,
            "sha": pm.digest(folder / "final.rgb"),
        },
    )
    print(p["scene"], a, s, total, flush=True)


def check_passthrough(root, t, p, until):
    # No synthetic performance measurements. Replay the archived RGB at
    # native resolution through the disabled compositor with non-unit alpha.
    shared = root.parent / "integrated/r13/huge" / p["scene"]
    if not (shared / "cycles/result.json").exists():
        return
    ref = load(shared / "cycles/result.json")["result"]
    if ref["transport"]["compositor"]:
        return
    mb.locked()
    assert load(shared / "input.json")["source"]["sha256"] == p["sha"]
    w, h = ref["transport"]["res"]
    raw = shared / "cycles/32-17431.rgb"
    assert pm.digest(raw) == ref["rows"][0]["rgb_sha256"]
    x = np.fromfile(raw, "<f4").reshape(h, w, 3)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        dest = Path(tmp)
        frame = np.zeros((h, w, 3, 4), dtype="<f4")
        # The native film and saved RGB are both top-down. unpack() and
        # Blender readback each invert rows exactly once.
        frame[:, :, 0, :3] = x
        frame[:, :, 0, 3] = np.linspace(0.25, 1.25, w, dtype="<f4")
        frame.tofile(dest / "0.film")
        del frame
        result = blender(
            t / "flat_check",
            "plain_output13",
            {
                "blend": p["source"],
                "scene": p["scene"],
                "out": str(dest),
                "source": str(dest),
                "compositor": "project",
                "width": w,
                "height": h,
                "spp": 1,
                "count": 1,
                "auto_threads": False,
            },
            until,
        )
        assert result["compositor"] is False and result["rows"][0]["sha"] == pm.digest(
            raw
        ) == pm.digest(dest / "0.rgb")
    mb.locked()


def native(root, d, t, p, until):
    if not (root / "round163/bounded.json").exists():
        build(root)
    assert b"NB_TRIAL_VECTOR_SUPPORT" in EXE.read_bytes()
    dump(t / "build.json", verify(root))
    check_passthrough(root, t, p, until)
    with tempfile.TemporaryDirectory(prefix=p["scene"] + "-", dir=HERE) as temp:
        work = Path(temp)
        cfg = {
            "scene": p["scene"],
            "blend": p["source"],
            "height": p["h"],
            "out": str(work),
        }
        cap = blender(
            t / "capture",
            "instanced",
            cfg
            | {
                "bulk_mesh": True,
                "edits": None,
                "seal": False,
                "pillow": sysconfig.get_paths()["purelib"],
            },
            until,
        )
        spec = load(work / "native.json")
        control = root.parent / "integrated/r13/huge" / p["scene"]
        if (d / "cycles/result.json").exists():
            ref = load(d / "cycles/result.json")
        else:
            assert load(control / "input.json")["source"]["sha256"] == p["sha"]
            ref = load(control / "cycles/result.json")["result"]
        spec["use_graph"] = ref["transport"]["compositor"]
        assert (
            spec["camera"][6:9] == controls(ref["transport"])
            and spec["frame"] == ref["transport"]["frame"]
        )
        size = sum(f.stat().st_size for f in work.rglob("*") if f.is_file())
        assert spec["height"] == 1080 and cap["stats"] == spec["stats"]
        dump(
            t / "capture.json",
            {
                k: spec[k]
                for k in (
                    "stats",
                    "frame",
                    "camera",
                    "height",
                    "width",
                    "atlas_bytes",
                    "notes",
                )
            }
            | {"hash": pm.digest(work / "native.json"), "disk": size},
        )
        if (work / "controls.json").exists():
            shutil.copyfile(work / "controls.json", t / "controls.json")
        print("native bytes", size, flush=True)
        times = []
        for i, (s, seq) in enumerate(zip(p["seeds"], p["order"], strict=True)):
            if all((d / draw_id(s, i, a) / "done.json").exists() for a in seq):
                continue
            assert all(not (d / draw_id(s, i, a)).exists() for a in seq)
            started = time.monotonic()
            if until - started < max([60] + [x * 1.22 for x in times]):
                dump(t / "pending.json", {"next": s})
                return
            for a in seq:
                arm(d, t, work, p, cfg, spec, s, i, a, until)
            times.append(time.monotonic() - started)
    dump(t / "paired.json", {"times": times})


def main(root, action, k, name, what):
    p = plan(root, k)
    d = root / ("round163" if k == "spring" else "round164")
    t = d / name
    if action == "check":
        return
    assert what in ("native", "ref", "all")
    if action == "run":
        assert not t.exists() and (d / "PLAN.md").exists()
        t.mkdir()
        if (d / "batch.json").exists():
            assert p == load(d / "batch.json")
        else:
            dump(d / "batch.json", p)
        mb.quiet.MAX_JOB_SECONDS = 550
        mb.batch(t, str(root), "worker", k, name, what)
        return
    mb.locked()
    assert action == "worker" and p == load(d / "batch.json")
    end = time.monotonic() + 526
    assert pm.digest(Path(p["source"])) == p["sha"]
    # Phone quality has priority. Keep the measurements inside the same
    # bounded queue turn, with distinct observers, controls, and receipts.
    phone = root / "round165"
    if (phone / "validation.json").exists() and not (phone / "ticket.json").exists():
        from trace_phone165 import supplement

        supplement(root, t)
    retest = root / "round167"
    if (retest / "validation.json").exists() and not (retest / "ticket.json").exists():
        from trace_phone165 import supplement

        supplement(root, t, 167)
    product = root / "round166"
    if (
        (product / "batch.json").exists()
        and not (product / "ticket.json").exists()
        and not (product / "cycles").exists()
        and end - time.monotonic() > 234
    ):
        from trace_product166 import supplement

        supplement(root, t)
    if what != "ref":
        if (
            os.environ.get("REPLAY_COMPACT") == "1"
            and shutil.disk_usage(d).free < 7 * G
        ):
            from trace_workingset167 import fit

            fit(t, min(end - 110, time.monotonic() + 52), 7 * G)
        native(root, d, t, p, end)
    if what != "native" and not (t / "pending.json").exists():
        reference(root, d, p, end)
    mb.locked()
    dump(t / "done.json", {"remaining": end - time.monotonic()})
    if (t / "pending.json").exists() or not (d / "common.json").exists():
        return
    if k == "junk":
        from trace_pair162 import remainder

        remainder(root, t, end)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), *sys.argv[2:])
