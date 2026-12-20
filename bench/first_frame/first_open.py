"""Render an uncached first PNG using the serial first-open presets.

Run from the checkout root under the shared GPU queue. A new host receives
the input name only after initialization. No prior generation is accepted.
For comparisons use a clean checkout of each release and its matching
pipeline pack. The historical baseline flag is an earlier preset.
"""
import argparse
from pathlib import Path
import sys

from instanced_preview import NAMES
from resident import SCENE_FILES


def command(scene, dest, *, pack=None, backend=None, pillow=None, baseline=False, barrier=False):
    if scene not in SCENE_FILES:
        raise ValueError("unknown project")
    if scene in NAMES:
        if not backend or not pillow or barrier:
            raise ValueError("instances require --backend and --pillow and a fresh open")
        args = ["bench/first_frame/instanced_preview.py", scene, str(dest), "--backend", str(backend),
                "--pillow", str(pillow), "--spp", "12"]
        if not baseline:
            args.extend(["--overlap", "--direct-manifest", "--phase-filter", "--eval-threads",
                         "8" if scene == "junk-shop" else "0"])
            if scene == "junk-shop":
                args.extend(["--workers", "3"])
            elif scene == "spring":
                # The host checks that a relocated gzip is self-contained.
                # Inflation and temporary writes count against the first PNG.
                args.append("--native-source")
        return args

    if not pack:
        raise ValueError("a verified pipeline pack is required")
    # These are the existing scene import contracts. The split path must
    # preserve object order for Skin/Subsurf and the collection instance IDs.
    split = scene == "monster"
    planned = scene == "classroom"
    workers = 4 if planned else 3 if split or not baseline else 2
    # Direct color texels bypass the atlas. A single remaining CPU page
    # needs one worker. Large multi-page projects retain independent lanes.
    original = scene == "sponza" and not baseline
    wide = scene == "bistro" and not baseline
    if original:
        workers = 1
    elif wide:
        workers = 4
    mip = 128 if original or wide else 160
    spp = 13 if split else 12
    # Keep the original bounded dispatches for the project that failed
    # the image check. Never silently substitute a failed first PNG.
    bounded = baseline or spp > 12 or scene == "sponza"
    args = ["bench/first_frame/new_scene.py", scene, "neo", str(dest), "--still-only", "--pipeline-pack",
            str(pack), "--short-pacing", "--spp", str(spp), "--height", "360", "--mip", str(mip),
            "--bulk-mesh", "--render-graph-only", "--shared-upload", "--chart-workers", str(workers),
            "--early-bvh", "--stream-mesh", "--group-bands", "--camera-only-bakes", "--overlap-geometry",
            "--install-on-start", "--bounded-bands" if bounded else "--fine-bands"]
    if original:
        args.extend(["--source-colors", "--texture-detail"])
    if planned:
        args.extend(["--stack-preview", "--preview-pages", "48,96,96,96,144,160,144", "--worker-plan",
                     "--subdivision-host", "2", "--isolate-subdivision", "--page-route", "0,1,3,3,0,2,1"])
    if split:
        args.extend(["--residual", "--scene-only", "--material-workers", "--share-source", "--split-collection",
                     "BAT", "--static-mesh", "--keep-charts"])
    else:
        args.append("--native-stream")
    if not baseline or not split:
        args.append("--defer-full")
    if not baseline:
        args.append("--stage-attributes")
        if not barrier:
            args.append("--native-source")
    if barrier:
        if not (split or planned):
            raise ValueError("already-open comparison only supported for the original scenes")
        args.append("--barrier")
    return args


def main():
    import os
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=SCENE_FILES)
    p.add_argument("dest", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--backend", type=Path)
    p.add_argument("--pillow", type=Path)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--barrier", action="store_true")
    args = command(**vars(p.parse_args()))
    os.execv(sys.executable, [sys.executable, *args])


if __name__ == "__main__":
    main()
