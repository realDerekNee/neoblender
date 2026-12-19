"""Sequential trials. Run only one renderer at a time on the Mac."""

import hashlib
import json
import sys

import numpy as np
from PIL import Image
from segments import export, quality_check
from time_run import run, tmp

# Set before reference generation. Includes a chunk boundary (59 -> 60).
pairs = [16, 59, 103, 146, 187, 229]
# Extra checks for Monster and the moving actor. No chunk boundaries.
holdout = [30, 76, 134, 201]
scenes = ["classroom", "monster", "motion"]


def reference(scene, starts=pairs):
    folder = tmp / f"{scene}-ref256"
    folder.mkdir(exist_ok=True)
    for start in starts:
        png = [folder / f"{i:03}.png" for i in (start, start + 1)]
        if all(p.is_file() for p in png):
            continue
        for trial in range(3):
            key = f"truth-{start}-{trial}"
            inputs = tmp / f"{scene}-{key}"
            if inputs.exists():
                continue
            row = run(scene, key, 256, "ref", start, 2)
            if row["code"] or row["errors"]:
                continue
            a, b = [np.array(Image.open(inputs / p.name).convert("RGB"), dtype="f") for p in png]
            change = np.mean(np.abs(a - b))
            if min(a.std(), b.std()) > 8 and 0.05 < change < 25:
                for p in png:
                    p.write_bytes((inputs / p.name).read_bytes())
                break
        else:
            raise RuntimeError(f"no valid reference for {scene} at {start}")


def settings(scene, key):
    mode = dict(ANIM_SHOT=8, ANIM_SHOT_AA=4, ANIM_SHOT_SCALE=1.20)
    samples = 8 if key == "cache8" else 64
    if scene == "classroom":
        mode["ANIM_SHOT_LAYERED"] = 1
    if scene == "motion":
        mode.update(ANIM_SHOT=5, ANIM_SHOT_SCALE=1.125)
        patch = {"cache8": 6, "cache64": 16, "more": 48}.get(key, 16)
        mode["ANIM_SHOT_MOVER"] = f"actor,88,48,128,244,{patch}"
    if key == "cache10":
        samples = 10
    if key in ("dense", "pool"):
        mode.update(ANIM_SHOT=12, ANIM_SHOT_SCALE=1.30)
    if key == "pool":
        mode["ANIM_SHOT_POOL"] = 1
    if key == "guide":
        mode["ANIM_SHOT_GUIDE"] = 2
    return samples, mode


def single(scene, key):
    samples, params = settings(scene, key)
    mode = "shot"
    if key.startswith("native"):
        samples, params, mode = int(key[6:]), {}, "video"
    marker = tmp / f"{scene}-{key}.json"
    if marker.is_file():
        row = json.loads(marker.read_text())
        assert (row["spp"], row["mode"], row["settings"]) == (samples, mode, params)
        assert hashlib.sha256(marker.with_suffix(".mp4").read_bytes()).hexdigest() == row["sha256"]
        return
    for attempt in range(6):
        name = key if attempt == 0 else key + f"-try{attempt}"
        dest = tmp / f"{scene}-{name}.mp4"
        if dest.exists():
            continue
        row = run(scene, name, samples, mode, **params)
        if row["code"] or row["errors"] or not quality_check(dest, 240):
            if mode == "video":
                raise RuntimeError(f"check native export {dest}")
            continue
        if mode == "shot":
            assert row["anchors"] == params["ANIM_SHOT"]
            if scene == "motion":
                assert row["patch_pixels"] > 0 and row["moved_tris"] > 0
        if name != key:
            primary = tmp / f"{scene}-{key}.mp4"
            if primary.exists():
                primary.rename(tmp / f"{scene}-{key}-failed.mp4")
            dest.rename(primary)
        marker.write_text(json.dumps(row))
        return
    raise RuntimeError(f"no valid output for {scene} / {key}")


if __name__ == "__main__":
    scene = sys.argv[1]
    assert scene in scenes
    for key in sys.argv[2:]:
        if key == "ref":
            reference(scene)
        elif key == "holdout":
            reference(scene, holdout)
        elif key == "desks":
            assert scene == "classroom"
            _, params = settings(scene, "cache64")
            params.update(
                ANIM_SHOT=3,
                ANIM_SHOT_SCALE=1.25,
                ANIM_SHOT_POOL=1,
                ANIM_SHOT_LOCK=1,
                ANIM_SHOT_PATCH="0,576,1920,504,8;384,288,288,320,16",
            )
            export(scene, key, 20, 60, "shot", **params)
        elif key in ("cut64", "cut32", "cut16"):
            assert scene == "motion"
            _, params = settings(scene, "cache64")
            if key == "cut16":
                params.update(ANIM_SHOT=7, ANIM_SHOT_SCALE=1.30, ANIM_SHOT_LOCK=1)
            elif key == "cut32":
                params.update(ANIM_SHOT=4, ANIM_SHOT_LOCK=1, ANIM_SHOT_MOVER="actor,88,48,128,244,20")
            else:
                params.update(ANIM_SHOT=2)
            export(scene, key, int(key[3:]), 60, "shot", **params)
        elif key.startswith("fine"):
            export(scene, key, int(key[4:]), 20, "fine")
        else:
            single(scene, key)
