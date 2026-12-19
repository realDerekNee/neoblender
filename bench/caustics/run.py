"""Local Mac benchmark runner. Each render holds its own monitored flock + shlock."""

import contextlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "core"))
import quiet

work = Path("target/caustics").resolve()
out = Path(os.getenv("CAUSTICS_OUT", "../../neoblender-renderer/caustics")).resolve()
studio = out.parent / "round1/eq5"
new = ("water", "whisky", "ring")
scenes = ("perfume_glass", *new)
blender = "/Applications/Blender.app/Contents/MacOS/Blender"


def size(name):
    return (1280, 720) if name == scenes[0] else (640, 360)


def guarded(log, args, **env):
    log.parent.mkdir(parents=True, exist_ok=True)
    args = list(map(str, args))
    print(log.stem, time.strftime("%T"), flush=True)
    old = os.environ.copy()
    for key in list(os.environ):
        if key.startswith("NB_CAUSTICS_"):
            del os.environ[key]
    os.environ.update(
        BENCH_REQUIRE_GPU="1",
        BENCH_DEVICE="gpu",
        NB_BENCH_STOP_ON_RESET="1",
        NB_CACHE_DIR=str(work / "cache"),
        NEOBLENDER_DAEMON="0",
        NEOBLENDER_BLENDER_MODE="oneshot",
        TMPDIR=str(work),
    )
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        with log.open("a") as err, contextlib.redirect_stderr(err):
            for _ in range(4):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    code = quiet.main(args.copy())
                if code == 75:
                    continue
                err.write(buf.getvalue())
                if code:
                    raise RuntimeError(f"{log} exit {code}")
                return buf.getvalue().splitlines()
        raise RuntimeError(f"{log} contention")
    finally:
        os.environ.clear()
        os.environ.update(old)


def executable(version, name="gpu_bench"):
    # Archived step builds are optional. Each experiment has explicit feature flags.
    path = work / version / name
    if version and version != "base" and not path.exists():
        return work / name
    return path


def nb(
    name,
    tag,
    spp=128,
    runs=3,
    seed=42,
    *,
    classic=False,
    den=True,
    adaptive=0,
    binary="",
    dump=False,
    **options,
):
    folder = out / tag / name
    w, h = size(name)
    flags = {
        "SEED": seed,
        "NB_RENDER_CORE": int(not classic),
        "NB_ADAPTIVE": adaptive,
        "DENOISE": int(den),
        "NB_CORE_DIFFUSE": 0,
    }
    if dump:
        flags.update(NB_DUMP_AOV=work / f"{name}-{tag.replace('/', '-')}")
    if name == "water":
        flags["NB_CAUSTICS_SHARP"] = 1
        if binary == "base":
            binary = "sharp"
    flags.update(options)
    rows = guarded(
        folder / "render.log",
        [executable(binary), "still", here / (name + ".nb"), w, h, spp, runs, folder],
        **flags,
    )
    rows = [json.loads(r) for r in rows]
    assert [x["spp"] for x in rows] == list(map(int, str(spp).split(",")))
    for row in rows:
        assert (row["device"], row["scene"], row["w"], row["h"]) == ("metal", name, w, h)
        assert Path(row["png"]).is_file()
        row.update(seed=seed, runs=runs, adaptive=adaptive, flags={k: str(v) for k, v in flags.items()})
        print(name, tag, row["spp"], row["denoiser"], round(row["warm_ms"] or row["first_ms"], 2), flush=True)
    (folder / "results.json").write_text(json.dumps(rows, indent=2))


def export(name):
    assert name in new
    # One-shot Blender child, no shared bridge or daemon. Export is untimed.
    env = dict(os.environ, NEOBLENDER_DAEMON="0", NEOBLENDER_BLENDER_MODE="oneshot", TMPDIR=str(work))
    while True:
        with quiet.lease() as holder:
            if holder and not quiet.competing() and quiet.owns(holder):
                print("export", name, flush=True)
                with (work / f"{name}.log").open("w") as log:
                    subprocess.run(
                        [
                            Path("target/release/neoblender").resolve(),
                            "eval",
                            here / (name + ".nb"),
                            "--blend",
                            work / (name + ".blend"),
                            "-W",
                            "640",
                            "-H",
                            "360",
                        ],
                        stdout=log,
                        stderr=log,
                        env=env,
                        check=True,
                        timeout=60,
                    )
                return
        quiet.wait_for_slot()


def cycles(name, tag, stage, parts):
    blend = (studio / "blend" if name == scenes[0] else work) / (name + ".blend")
    folder = out / tag / name
    lines = guarded(
        folder / (stage + ".log"),
        [
            blender,
            "-b",
            blend,
            "--python-exit-code",
            "1",
            "--python",
            here / "cycles.py",
            "--",
            name,
            folder,
            stage,
            parts,
        ],
    )
    rows = [json.loads(r[4:]) for r in lines if r.startswith("ROW ")]
    assert rows and all(x["gpus"] and x["device"] == "metal" and x["scene"] == name for x in rows)
    assert not any("GPU rendering failed" in r or "Metal error" in r for r in lines)
    print(name, stage, [round(x.get("warm_ms", x.get("total_ms", 0))) for x in rows], flush=True)
    (folder / (stage + ".json")).write_text(json.dumps(rows, indent=2))


def reference(name):
    parts = studio / "ref_chunks" / name if name == scenes[0] else out / "reference" / name
    if name in new:
        for k in range(0, 8192, 2048):
            key = f"chunk{k}"
            if not (parts / (key + ".json")).is_file():
                cycles(name, "reference", key, "-")
                time.sleep(1)
    cycles(name, "reference", "combine", parts)


def stripes(name):
    """Untimed high-spp diagnostics. Limit per-job exposure and preserve full film Sobol coordinates."""
    from PIL import Image

    dest = out / "probe/converged" / name
    dest.mkdir(parents=True, exist_ok=True)
    width, height = size(name)
    block = 24 if width == 1280 else 40
    flags = {
        "NB_RENDER_CORE": 1,
        "NB_WAVEFRONT": 1,
        "NB_ADAPTIVE": 0,
        "NB_CAUSTICS_DELTA": 1,
        "NB_CAUSTICS_SHARP": int(name == "water"),
        "DENOISE": 0,
    }
    full = Image.new("RGB", (width, height))
    for y in range(0, height, block):
        h = min(block, height - y)
        rect = [0, y, width, h]
        file = dest / f"strip_{y:04}.png"
        receipt = file.with_suffix(".json")
        if not (file.exists() and receipt.exists()):
            lines = guarded(
                file.with_suffix(".log"),
                [
                    work / "core_bench",
                    here / (name + ".nb"),
                    "metal",
                    8192,
                    ",".join(map(str, rect)),
                    file,
                    width,
                    height,
                ],
                **flags,
            )
            row = json.loads(lines[-1])
            assert row["rect"] == rect and row["device"] == "metal" and row["spp"] == 8192
            receipt.write_text(json.dumps(row))
        assert json.loads(receipt.read_text())["rect"] == rect
        with Image.open(file) as image:
            assert image.size == (width, h)
            full.paste(image.convert("RGB"), (0, y))
    path = dest / (name + "_8192spp.png")
    full.save(path)
    row = {
        "scene": name,
        "device": "metal",
        "spp": 8192,
        "denoiser": "none",
        "png": str(path),
        "flags": {k: str(v) for k, v in flags.items()},
        "strip_height": block,
        "w": width,
        "h": height,
        "seed": 42,
    }
    (dest / "results.json").write_text(json.dumps([row], indent=2))
    print("verified strips", name, flush=True)


def main(stage, names):
    for name in names:
        assert name in scenes
        if stage in ("v2", "v3", "v4"):
            binary = stage
            flags = {"NB_CAUSTICS_GUIDE": 1} if name == "water" else {"NB_CAUSTICS_DELTA": 1}
            if stage == "v4":
                flags["NB_CAUSTICS_CHAIN"] = 1
            nb(
                name,
                stage,
                "160,256,512",
                adaptive=0.02,
                binary=binary,
                NB_CAUSTICS_ADAPT=1,
                NB_DENOISER="quality",
                NB_CORE_AUX="selective",
                NB_DEBUG=1,
                NB_WAVEFRONT=1,
                **flags,
            )
        elif stage in ("focus", "focusDelta"):
            nb(
                name,
                stage,
                "112,144,192",
                3,
                binary="base" if stage == "focus" else "v3",
                adaptive=0.01,
                NB_CAUSTICS_DELTA=int(stage == "focusDelta"),
                NB_WAVEFRONT=1,
                NB_CORE_FOCUS=12,
                NB_CORE_AUX="selective",
                NB_DENOISER="quality",
            )
        elif stage == "bracket":
            assert name == "perfume_glass"
            cycles(name, "cyclesFine", "0.01", "320,384,448")
        elif stage == "replicate":
            assert name == "perfume_glass"
            for seed in (42, 171, 353):
                if seed != 42:
                    nb(name, "replica/classic" + str(seed), 128, 3, seed, binary="base", classic=True)
                for delta in [0, 1] if seed != 171 else [1, 0]:
                    nb(
                        name,
                        f"replica/d{delta}-{seed}",
                        144,
                        3,
                        seed,
                        adaptive=0.01,
                        NB_CAUSTICS_DELTA=delta,
                        NB_WAVEFRONT=1,
                        NB_CORE_FOCUS=12,
                        NB_CORE_AUX="selective",
                        NB_DENOISER="quality",
                    )
        elif stage == "tests":
            test = max(
                (
                    x
                    for x in Path("target/release/deps").glob("neoblender_render-*")
                    if x.is_file() and os.access(x, os.X_OK)
                ),
                key=lambda x: x.stat().st_mtime,
            )
            guarded(
                work / "tests-mask.log", [test, "--ignored", "core_metal_caustic_mask", "--test-threads=1"]
            )
            guarded(work / "tests.log", [test, "--test-threads=1"])
            return
        elif stage == "converge":
            stripes(name)
        elif stage == "hq":
            nb(
                name,
                stage,
                "512,1024",
                3,
                binary="v3",
                NB_CAUSTICS_DELTA=1,
                NB_WAVEFRONT=1,
                NB_DENOISER="quality",
                NB_CORE_AUX="selective",
            )
        elif stage == "raw":
            for seed in (42, 171):
                nb(
                    name,
                    "probe/test" + str(seed),
                    128,
                    1,
                    seed,
                    den=False,
                    dump=True,
                    binary="v3",
                    NB_CAUSTICS_GUIDE=1,
                    NB_CAUSTICS_DELTA=1,
                    NB_WAVEFRONT=1,
                )
        elif stage == "crop":
            for delta in (0, 1):
                dest = out / "edge" / f"delta{delta}.png"
                guarded(
                    dest.with_suffix(".log"),
                    [
                        executable("v3", "core_bench"),
                        here / (name + ".nb"),
                        "metal",
                        8192,
                        "614,350,118,50",
                        dest,
                    ],
                    NB_ADAPTIVE=0,
                    NB_RENDER_CORE=1,
                    NB_WAVEFRONT=1,
                    NB_CAUSTICS_DELTA=delta,
                )
        elif stage == "v1":
            nb(
                name,
                "v1",
                "160,256,512",
                adaptive=0.02,
                binary="v1",
                NB_CAUSTICS_ADAPT=1,
                NB_DENOISER="quality",
                NB_CORE_AUX="selective",
                NB_DEBUG=1,
                NB_WAVEFRONT=1,
            )
        elif stage == "control":
            for cutoff in ("0.02", "0.05"):
                cycles(name, "cycles" + cutoff, cutoff, "64,128,256")
                time.sleep(1)
        elif stage == "watercheck":
            nb(name, "sharp", 256, 1, den=True, binary="sharp")
        elif stage == "ref":
            reference(name)
        elif stage in ("0.01", "0.02", "0.05"):
            cycles(name, "cycles" + stage, stage, "64,128,256,512")
        elif stage == "probe":
            for seed in (42, 171):
                nb(
                    name,
                    "probe/raw" + str(seed),
                    128,
                    1,
                    seed,
                    den=False,
                    dump=True,
                    binary="base",
                    NB_WAVEFRONT=1,
                )
            nb(
                name,
                "probe/profile",
                8,
                3,
                den=False,
                binary="base",
                NB_WAVEFRONT=1,
                NB_PROFILE_PASSES=1,
                NB_DEBUG=1,
            )
        elif stage == "preview":
            nb(name, "preview", 32, 1, binary="base", NB_WAVEFRONT=1)
        elif stage == "prepare":
            export(name)
            reference(name)
        elif stage == "export":
            export(name)
        elif stage == "classic":
            nb(name, "classic", "64,128,256", binary="base", classic=True)
        else:
            raise ValueError(stage)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or scenes)
