"""Rerun the matched Studio and water trials. All processes require the workspace GPU lock."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scene_profile import flag, from_file, require_effective
from locked import REPORT, ROOT, WORK, locked
from release_policy import require_fresh_guides

BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
SCENES = ["phone_dark", "perfume_glass", "speaker_light"]
BASE = REPORT / "round1/eq5"
BIN = ROOT / "target/intbin/gpu_bench"
SEEDS = [365, 2027, 7919]
FLAGS = {
    "NB_PHYSICS_REFERENCE": 0,
    "NB_WAVEFRONT": 1,
    "NB_RENDER_CORE": 1,
    "NB_DENOISER": "quality",
    "NB_STILL_EXACT_GUIDES": 0,
    "NB_CORE_DIFFUSE": 0,
    "BENCH_REQUIRE_GPU": 1,
    "BENCH_DEVICE": "gpu",
    "DENOISE": 1,
}
CORE = {
    "NB_CORE_LOBES": 1,
    "NB_CORE_FOCUS": 12,
    "NB_CORE_REFINE": 80,
    "NB_CORE_SURROUND": 8,
    "NB_CORE_EARLY_SPAN": 1,
    "NB_CORE_ROI": 16,
    # R11 stills use both full guides with the standard OIDN prefilter.
    "NB_OIDN_PREFILTER": "accurate",
    "NB_CORE_DIM": 0,
    "NB_CORE_RECT": 0,
    "NB_CORE_STABLE": 0,
    "NB_CORE_DARK": 0,
    "NB_ADAPTIVE": 0.01,
}
WATER = {
    "NB_CORE_AUX": "selective",
    "NB_CAUSTICS_SHARP": 0,
    "NB_CAUSTICS_ADAPT": 2,
    "NB_CAUSTICS_ADJOINT": 1,
    "NB_CAUSTICS_TRANSPORT": "cascade",
    "NB_CAUSTICS_FUSED": 1,
    "NB_CAUSTICS_K": 32768,
    "NB_CAUSTICS_GRID": 704,
    "NB_CAUSTICS_SIGMA": 5,
    "NB_ADAPTIVE": 0.005,
}


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def reference(dest, name, timed=None):
    """Verify both outputs of one raw integration render, including at scoring time."""
    from product_controls import check

    folder = dest.parent / "references" / name
    meta = json.loads((folder / "receipt.json").read_text())
    png = folder / "common.png"
    r = meta["row"]
    if (meta["head"] != (dest.parent / "revision.txt").read_text().strip()
            or meta["source"] != digest(BASE / f"blend/{name}.blend")
            or digest(png) != meta["png"] or digest(png.with_suffix(".npy")) != meta["linear"]
            or r["spp"] != 8192 or r["adaptive"] or r["denoiser"] != "NONE"
            or (r["w"], r["h"]) != (1280, 720) or r["device"] != "METAL"
            or r["chunks"] != 16 or len(set(r["chunk_means"])) != 16
            or meta["args"]["chunk"] != 512 or len(meta["chunks"]) != 16):
        raise ValueError(f"stale or invalid reference {name}")
    controls = check(r["transport"], from_file(dest.parent, name))
    if timed is not None and (controls != timed["transport"] or timed["blender"] != r["blender"]
                              or timed["gpus"] != controls["metal"]):
        raise ValueError(f"control/reference mismatch for {name}")
    return png


def prepare_reference(dest, name):
    folder = dest.parent / "references" / name
    if (folder / "receipt.json").exists():
        return reference(dest, name)
    folder.mkdir(exist_ok=False, parents=True)
    png = folder / "common.png"
    src = BASE / f"blend/{name}.blend"
    args = dict(integration_audit=True, out=str(png), w=1280, h=720, spp=8192, chunk=512,
                device="METAL", work=str(folder / "chunks"))
    print(time.strftime("%T"), "new audit reference", name, flush=True)
    job = locked([BLENDER, "-b", "--factory-startup", "-Y", src, "--python-exit-code", "1",
                  "-P", "bench/cycles_ref_chunked.py", "--", json.dumps(args)],
                 capture_output=True, text=True)
    (folder / "reference.log").write_text(job.stderr + "\n" + job.stdout)
    job.check_returncode()
    row, = [json.loads(x.removeprefix("CYCLESJSON ")) for x in job.stdout.splitlines()
            if x.startswith("CYCLESJSON ")]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = dict(head=head, source=digest(src), png=digest(png), linear=digest(png.with_suffix(".npy")),
                args=args, row=row, chunks={p.name: digest(p) for p in sorted((folder / "chunks").glob("*.exr"))})
    (folder / "receipt.json").write_text(json.dumps(meta, indent=2))
    return reference(dest, name)


def run(folder, cmd, flags, prefix, scene, input_file, ref_file):
    require_fresh_guides(flags)
    folder.mkdir(exist_ok=True, parents=True)
    result = folder / "result.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "BENCH_"))}
    env.update({k: str(v) for k, v in flags.items()})
    meta = {
        "input_sha256": digest(input_file),
        "ref_sha256": digest(ref_file),
        "binary_sha256": digest(cmd[0]),
        "command": list(map(str, cmd)),
        "flags": flags,
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    if result.exists():
        old = json.loads(result.read_text())
        if (
            any(meta[k] != old[k] for k in meta)
            or digest(old["row"]["png"]) != old["png_sha256"]
        ):
            raise ValueError(f"stale trial: {folder}")
        return
    if any(folder.glob("trial*.log")):
        raise FileExistsError(f"archive the failed attempt before starting a new trial: {folder}")
    print(time.strftime("%T"), folder.name, flush=True)
    for n in range(3):
        job = locked(cmd, env=env, capture_output=True, text=True)
        (folder / f"trial{n}.log").write_text(job.stderr + "\n" + job.stdout)
        if job.returncode != 75:
            break
        time.sleep(2)
    job.check_returncode()
    rows = [json.loads(x[len(prefix) :]) for x in job.stdout.splitlines() if x.startswith(prefix or "{")]
    assert len(rows) == 1, folder
    r = rows[0]
    if r["device"].lower() != "metal" or not r["warm_ms"] > 0:
        raise ValueError(r)
    if not prefix:
        assert r["scene"] == scene and r["denoiser"] == "oidn-quality-metal"
        require_effective(job.stderr, from_file(folder.parent.parent, scene))
    elif scene == "water":
        from product_controls import check
        check(r["transport"], from_file(folder.parent.parent, scene))
    elif scene != "water":
        assert r["gpus"] and r["scene"] == scene
        reference(folder.parent, scene, r)
    print(scene, r["spp"], round(r["warm_ms"], 2), flush=True)
    result.write_text(json.dumps(dict(meta, row=r, png_sha256=digest(r["png"])), indent=2))
    time.sleep(1.5)


def neo(dest, name, seed, tag="core", cap=160, extra=None):
    if name == "perfume_glass" and cap == 192 and seed == 233:
        raise ValueError("suspended 720p perfume configuration after Metal Hang")
    if name == "speaker_light" and cap == 128 and seed in (233, 2027):
        raise ValueError("suspended 720p speaker configuration after Metal Hang")
    water = name == "water"
    w, h = (640, 360) if water else (1280, 720)
    src = ROOT / "bench/caustics/water.nb" if water else REPORT / f"round1/scenes/{name}.nb"
    folder = dest / f"{name}-{tag}-{seed}"
    ref = dest.parent / "reference/water/ref.png" if water else reference(dest, name)
    flags = dict(FLAGS, **(WATER if water else CORE), SEED=seed)
    flags.update(extra or {})
    flags["NB_SCENE_TRANSPORT"] = flag(from_file(dest.parent, name))
    run(
        folder,
        [BIN, "still", src, str(w), str(h), str(cap), "3" if water else "4", folder],
        flags,
        "",
        name,
        src,
        ref,
    )


def cycles(dest, name):
    folder = dest / (name + "-cycles")
    src = BASE / f"blend/{name}.blend"
    cy = {
        "out": str(folder),
        "stem": name,
        "integration_audit": True,
        "w": 1280,
        "h": 720,
        "denoiser": "OPENIMAGEDENOISE",
        "device": "METAL",
        "adaptive": True,
        "mode": "still",
        "spp": [dict(zip(SCENES, [256, 512, 32]))[name]],
        "runs": 4,
        "dither": 0,
    }
    if name == "phone_dark":
        cy["threshold"] = 0.05
    run(
        folder,
        [
            BLENDER,
            "-b",
            "--factory-startup",
            "-Y",
            src,
            "--python-exit-code",
            "1",
            "-P",
            "bench/cycles_gpu_bench.py",
            "--",
            json.dumps(cy),
        ],
        {},
        "CYCLESJSON ",
        name,
        src,
        reference(dest, name),
    )


def product(dest, name):
    """One product per FIFO ticket. Use the same flags on its linear replay."""
    prepare_reference(dest, name)
    cycles(dest, name)
    if name == "speaker_light":
        for seed in SEEDS:
            neo(dest, name, seed, "paced64", 64, {
                "NB_CORE_PACED": 1, "NB_ADAPTIVE": 0.05, "NB_CORE_FOCUS": 0,
                "NB_CORE_REFINE": 0, "NB_CORE_SURROUND": 0,
            })
        return
    for seed in SEEDS:
        neo(dest, name, seed)
    fixed_product(dest, name, {"phone_dark": 256, "perfume_glass": 512}[name])


def fixed_product(dest, name, cap):
    if name == "speaker_light" and cap == 128:
        raise ValueError("suspended 720p speaker configuration after Metal Hang")
    for seed in SEEDS:
        neo(dest, name, seed, f"fixed{cap}", cap, {
            "NB_CORE_FOCUS": 0, "NB_CORE_REFINE": 0, "NB_CORE_SURROUND": 0,
            "NB_ADAPTIVE": 0, "NB_CORE_ROI": 0,
        })


def main(dest, modes):
    dest = REPORT / "integrated" / dest / "stills"
    for name in SCENES:
        if name in modes:
            product(dest, name)
    if "core" in modes:
        for i in SEEDS:
            for s in SCENES:
                neo(dest, s, i)
    if "cycles" in modes:
        for s in SCENES:
            cycles(dest, s)
    for cap in (128, 256):
        if f"fixed{cap}" in modes:
            fixed_product(dest, "speaker_light", cap)
    if "actual" in modes:
        fixed_product(dest, "phone_dark", 256)
        fixed_product(dest, "perfume_glass", 512)
        product(dest, "speaker_light")
    if "water" in modes:
        for i in (42, 171, 353):
            neo(dest, "water", i, "cascade", 3072)
    if "water-cycles" in modes:
        src = WORK / ".worktrees/nb-caustics/target/caustics/water.blend"
        folder = dest / "water-cycles"
        run(
            folder,
            [
                BLENDER,
                "-b",
                "--factory-startup",
                "-Y",
                src,
                "--python-exit-code",
                "1",
                "-P",
                "bench/caustics/cycles.py",
                "--",
                "water",
                folder,
                "raw",
                "8192",
                "scene",
            ],
            {},
            "ROW ",
            "water",
            src,
            dest.parent / "reference/water/ref.png",
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
