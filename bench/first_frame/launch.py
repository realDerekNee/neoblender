"""One render from a new process, including host and shader startup.

Run from the repository under the GPU queue. An installed distribution
locates the two device-compatible archives beside the renderer executable.
No scene, chart or kernel cache directory is inherited from a previous run.
"""
import time

ENTRY_NS = time.time_ns()

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile


def check_pack(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    files = manifest["files"]
    if (manifest.get("still_only") is not True or len(files) != (8 if manifest.get('extended') is True else 2) or
            manifest["arch"] != platform.machine() or manifest["os"] != platform.mac_ver()[0]):
        raise ValueError("rebuild the still pack on a matching system")
    for name, data in files.items():
        if not re.fullmatch(r"render-[0-9a-f]{32}\.metallib", name):
            raise ValueError("unexpected still archive")
        path = folder / name
        if (path.stat().st_size != data["bytes"] or
                hashlib.sha256(path.read_bytes()).hexdigest() != data["sha256"]):
            raise ValueError("damaged Metal pipeline pack")
    return manifest


def launch_args(scene, tier, output, tag, pack, *, keep=False, defer=False):
    if tier in ("cycles", "cycles-stock"):
        return [scene, "cycles", str(output), "--tag", tag, "--spp", "4", "--height", "360"]
    classroom = scene == "classroom"
    # Monster's legacy Cycles light selection needs 13 samples for the
    # preview to reach the paired SSIM threshold on both references.
    args = [scene, "neo" if tier == "hosts" else "fast", str(output),
            "--spp", "12" if classroom else "13", "--height", "360", "--still-only", "--short-pacing",
            "--bulk-mesh", "--render-graph-only", "--stream-mesh", "--early-bvh", "--shared-upload",
            "--chart-workers", "4" if classroom and tier == "hosts" else "3"]
    if tier == "compile":
        args += ["--uncached-shaders"]
    else:
        args += ["--pipeline-pack", str(pack)]
    if keep:
        args += ["--keep-charts"]
    if defer:
        args += ["--defer-full"]
    if classroom:
        # Hosted Classroom stays on serial 12K grids. No concurrent
        # encoders or pre-encoding on the default first-open path.
        args += ["--native-stream", "--bounded-bands" if tier == "hosts" else "--fine-bands", "--group-bands",
                 "--preview-pages", "96,96,96,96,144,160,160"]
    else:
        # Single bounded grid per command on the fresh-compile path.
        # Never use R8's grouped Monster forced-build combination.
        args += ["--bounded-bands", "--residual"]
    if tier == "hosts":
        args += ["--install-on-start", "--camera-only-bakes", "--overlap-geometry", "--mip", "160"]
        if classroom:
            args += ["--stack-preview", "--worker-plan", "--subdivision-host", "2", "--isolate-subdivision",
                     "--page-route", "0,1,2,2,0,3,1"]
            if not defer:
                args.append("--background-refine")
        else:
            args += ["--group-bands", "--material-workers", "--share-source", "--split-collection", "BAT",
                     "--static-mesh", "--scene-only"]
    else:
        args += ["--tag", tag, "--early-materials", "--eager-shaders", "--parallel-geometry",
                 "--stream-charts", "--bake-threads", "4", "--mip-size", "160"]
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["classroom", "monster"])
    parser.add_argument("tier", choices=["cycles", "cycles-stock", "shipped", "compile", "hosts"])
    parser.add_argument("dest", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--keep-charts", action="store_true")
    parser.add_argument("--defer-full", action="store_true")
    parser.add_argument("--tag")
    a = parser.parse_args()
    cycles = a.tier.startswith("cycles")
    installed = a.tier in ("shipped", "hosts")
    if (not installed and a.pack) or (cycles and (a.keep_charts or a.defer_full)):
        parser.error("incompatible cold-start options")
    if a.tier == "hosts" and a.tag:
        parser.error("the fresh host group uses the first tag")
    tag = a.tag or ("first" if a.tier == "hosts" else "cycles" if cycles else "neo")
    dest = a.dest.resolve()
    if dest.exists():
        parser.error("launch into a new directory")
    dest.parent.mkdir(exist_ok=True, parents=True)
    if installed:
        from resident import driver
        pack = (a.pack or Path(driver.BINARY).parent / "first-frame-metal").resolve(strict=True)
        check_pack(pack)
    else:
        pack = None
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".cold-") as tmp:
        config = Path(tmp) / "config"
        config.mkdir()
        os.environ.update(BLENDER_USER_RESOURCES=tmp, BLENDER_USER_CONFIG=str(config))
        os.environ.pop("CYCLES_METAL_DISABLE_BINARY_ARCHIVES", None)
        if a.tier == "cycles":
            os.environ["CYCLES_METAL_DISABLE_BINARY_ARCHIVES"] = "1"
        sys.argv[1:] = launch_args(a.scene, a.tier, dest, tag, pack, keep=a.keep_charts, defer=a.defer_full)
        if a.tier == "hosts":
            from new_scene import main as run
        else:
            from resident import driver
            run = driver.main
        run(launched_ns=ENTRY_NS)
        result = json.loads((dest / (tag + ".json")).read_text())
        if cycles:
            if (result["archives_disabled"] != (a.tier == "cycles") or
                    Path(result["config"]).resolve() != config or result["launch_ns"] != ENTRY_NS):
                raise ValueError("wrong Cycles process or cache path")
        else:
            stages = result["first_stages"]
            if (installed != bool(result["pipeline_pack"]) or installed != (stages.get("bundle_hit") == (2 if a.tier == "hosts" else 1))
                    or stages.get("bundle_miss") or result.get("cache_hit") or result["device"] != "metal"):
                raise ValueError("unexpected Metal or cache path")
            if not installed and result["variant"] != ENTRY_NS:
                raise ValueError("unconfirmed fresh compilation")
        stamp = dict(tier=a.tier, pid=os.getpid(), launch_ns=ENTRY_NS, user_config=str(config),
                     pack=str(pack) if installed else None, args=sys.argv[1:],
                     total_ms=result.get("process_to_png_ms", result["file_to_png_ms"]))
        (dest / "launch.json").write_text(json.dumps(stamp, indent=2) + "\n")


if __name__ == "__main__":
    main()
