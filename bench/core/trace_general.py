"""Cross-scene flag sweeps. A no-op is a negative control, never a win."""

import json
import os
import re
import shutil
import sys
from pathlib import Path

import metal_batch as mb
import numpy as np
import product_metal as pm
import trace_cpu_film as cpu
import trace_production_r8 as pr
from product_linear import load
from trace_breakdown import dump, execute
from trace_schedule import swap
from trace_stable import validate

BUILD = pm.work / "production-153"
EXE = pr.LOCAL / "production153"
PRODUCTS = ("phone_dark", "perfume_glass")
PREPARED = (*pr.SCENES, "spring", "junk")
STUDIO = pm.work / "v154/gpu_bench"
SEED = 24109


def build():
    # Port exactly the same indirection elimination to the prepared-scene
    # adapter, leaving transparent offsets and candidate ordering alone.
    shutil.copytree(pr.BUILD, BUILD)
    lib = Path("crates/neoblender-render/src")
    metal = lib / "metal_pt.metal"
    ref = metal.read_text()
    patch = ref[
        ref.index("// The opaque build emits") : ref.index("// Ray Tracing Gems ch. 6:")
    ]
    target = BUILD / metal
    src, count = re.subn(
        r"((?:c\.)?prim_to_tri)\[((?:h|hh|hit)\.primitive_id|q\.get_(?:candidate|committed)_primitive_id\(\))\]",
        r"opaque_id(\1,\2)",
        target.read_text(),
    )
    print("lookups", count, flush=True)
    assert count >= 14
    target.write_text(src)
    swap(target, "// Ray Tracing Gems ch. 6:", patch + "// Ray Tracing Gems ch. 6:")
    host = target.with_suffix(".rs")
    swap(
        host,
        "        let mut src = format!(",
        """        let direct=std::env::var("NB_CORE_DIRECT_ID").as_deref()==Ok("1");
        let pinned=format!("#define NB_DIRECT_ID {}\\n{pinned}",u8::from(direct));
        let mut src = format!(""",
    )
    swap(
        host,
        "    let n_opaque = sc.n_opaque;",
        """    let n_opaque = sc.n_opaque;
    if std::env::var("NB_CORE_DIRECT_ID").as_deref()==Ok("1") {
        eprintln!("nb: primitive identity eligible={}", !has_transparent);
    }""",
    )
    for p in (BUILD / "crates").rglob("*.rs"):
        p.touch()
    cpu.BUILD = BUILD
    shutil.copy2(cpu.build("production"), EXE)


def plan(root):
    jobs = []
    scenes = list(PRODUCTS + PREPARED)
    variants = {
        "id": {"NB_CORE_DIRECT_ID": "1"},
        "early": {"NB_CORE_EARLY_RR": "1"},
        "scan": {"NB_CORE_SCANLINES": "1"},
        "slot": {"NB_CORE_SCANLINES": "1", "NB_CORE_PLANE_EDGE": "5"},
        "sample": {"NB_CORE_GLASS_STRATA": "nested"},
        **{
            label: {"NB_CORE_GLASS_STRATA": label, "NB_CORE_GLASS_DETAIL": "1"}
            for label in ["nested", "pair", "soft"]
        },
    }
    for index, k in enumerate(scenes):
        names = list(variants)
        if index % 2:
            names.reverse()
        names = names[index:] + names[:index]
        for mode in ["base", *names, "end"]:
            opts = variants.get(mode, {})
            tag = f"ref{mode}_{SEED}"
            if k in PRODUCTS:
                if k == PRODUCTS[0]:
                    src = load(root / "round150/batch.json")["jobs"][0]["job"]
                    settings = src["settings"].copy()
                    del settings["NB_CORE_SCANLINES"]
                else:
                    src = next(
                        j
                        for j in load(root / "round140/batch.json")["jobs"]
                        if j["mode"].startswith("refControl_")
                    )
                    settings = src["settings"] | {"NB_CORE_GLASS_WALK": "4"}
                assert src["scene"] == k
                j = src | {
                    "mode": tag,
                    "program": str(STUDIO),
                    "seed": SEED,
                    "settings": settings | opts,
                }
                sha = pm.digest(pm.work / "scenes" / f"{k}.nb")
            else:
                original = load(root / "round149/batch.json")["jobs"][0]["job"]
                j = original | {
                    "name": k,
                    "tag": "r153_" + tag,
                    "out": str(pr.LOCAL / k),
                    "seed": SEED,
                    "spp": 8,
                }
                path = pr.LOCAL / k / "scene.json"
                sha = pm.digest(path)
                limits = load(path)["limits"]
                opts = opts | {
                    "CORE_COMPARE_RR": "early" if mode == "early" else "late",
                    "NB_CLAMP_INDIRECT": str(int(limits["clamp"][1] > 0)),
                    "NB_FILTER_GLOSSY": str(int(limits["blur"] > 0)),
                }
            jobs.append(
                {"scene": k, "variant": mode, "job": j, "flags": opts, "input": sha}
            )
    return {
        "studio": pm.digest(STUDIO),
        "adapter": pm.digest(EXE),
        "seed": SEED,
        "defaults": pr.ENV,
        "jobs": jobs,
    }


def run_one(d, rec, exe=EXE):
    k, mode, j = rec["scene"], rec["variant"], rec["job"]
    print("cross", k, mode, flush=True)
    if k in PRODUCTS:
        r = execute(d, **(j | {"program": Path(j["program"])}))
        assert not any(r["limits"])
        folder = d / k / j["mode"]
        if r["drift"]:
            # Keep a quarantined hot sequence out of all score tables.
            # The orchestrator may still run independent candidates.
            dump(folder / "invalid.json", {"drift": r["drift"]})
            print("pixel mismatch", k, j["mode"], r["drift"], flush=True)
            if d.name not in {
                "round153",
                "round155",
                "round156",
                "round158",
                "round159",
                "round160",
            }:
                raise ValueError("render changed between hot frames")
            return
        log = (folder / "gpu.log").read_text()
        validate(j, log)
        if k == PRODUCTS[1] and j["settings"].get("NB_CORE_GLASS_STRATA"):
            assert log.count("nb: glass strata=") == j["runs"]
        if mode == "id":
            assert "primitive identity eligible=" in log
        return
    folder = d / k / j["tag"]
    folder.mkdir(parents=True)
    out = Path(j["out"])
    assert out.parent == pr.LOCAL
    source = load(out / "scene.json")
    env = {**os.environ, **pr.ENV, **rec["flags"]}
    log = mb.run_child([str(exe), json.dumps(j)], env, folder / "gpu.log")
    validate_output(rec, log, folder, out, source)


def validate_output(rec, log, folder, out, source):
    j, mode = rec["job"], rec["variant"]
    (r,) = [json.loads(x[7:]) for x in log.splitlines() if x.startswith("RESULT ")]
    assert r["device"] == "metal" and r["seeds"] == [j["seed"]] * j["runs"]
    assert (r["width"], r["height"]) == (source["width"], source["height"])
    assert r["applied_profile"] == "scene" and "Metal retry" not in log
    assert r["controls"] == source["limits"]["clamp"] + [source["limits"]["blur"]]
    assert (
        "benchmark early_termination=" + ("true" if mode == "early" else "false") in log
    )
    limits = re.findall(r"ray limits traversal=(\d+) shadow=(\d+) bounce=(\d+)", log)
    assert all(x == ("0", "0", "0") for x in limits)
    for ext in ("linear", "raw"):
        p = out / f"{j['tag']}.{ext}"
        # Fused Metal NN keeps noisy radiance device-side. The zero-byte
        # CPU vector is unavailable, never a matching raw image.
        if (
            ext == "raw"
            and r["denoiser"] == "metal-nn"
            and j["spp"] == 8
            and p.stat().st_size == 0
        ):
            r[ext] = None
            continue
        assert (
            p.stat().st_size == r["width"] * r["height"] * 12
            and np.isfinite(np.fromfile(p, "<f4")).all()
        )
        r[ext] = pm.digest(p)
    dump(folder / "actual.json", r)


def run(root, action):
    d = root / "round153"
    jobs = plan(root)
    if action == "run":
        assert (d / "PLAN.md").exists() and not (d / "batch.json").exists()
        assert (root / "round152/lease.json").exists()
        dump(d / "batch.json", jobs)
        mb.quiet.MAX_JOB_SECONDS = 410
        mb.batch(d, str(root), "worker")
        return
    assert action == "worker" and jobs == load(d / "batch.json")
    mb.locked()
    for rec in jobs["jobs"]:
        run_one(d, rec)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(Path(sys.argv[1]).resolve(), sys.argv[2])
