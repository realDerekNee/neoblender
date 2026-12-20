"""Isolate R8 captures and stop file, sharing one host guard with earlier rounds."""

import os
import sys
import json
from pathlib import Path
import slot

base = Path("target/vol8")
base.mkdir(exist_ok=True, parents=True)
slot.base, slot.stop = base, base / "stop"
here = Path("bench/volume/v8")
scenes = ("phone", "stage", "perfume")

# Small PNG-only jobs should not queue behind full-float cache writes
# when the disk is near the separate 8 GiB reference threshold.
dispatch = slot.dispatch


def short(args, log, **kw):
    kw.setdefault("min_disk", 6.5)
    while not slot.stop.exists() and slot.shutil.disk_usage(base).free < kw["min_disk"] * 2**30:
        slot.time.sleep(12)
    return dispatch(args, log, **kw)


slot.dispatch = short


def saved(n):
    return json.loads((base / "saved.json").read_text())[n]["cycles"]


def align(n):
    # R6 switches are boolean. The indirect cap is 10 per channel (L1=30).
    c = saved(n)
    assert [
        c[k]
        for k in (
            "sample_clamp_direct",
            "sample_clamp_indirect",
            "blur_glossy",
            "max_bounces",
            "diffuse_bounces",
            "glossy_bounces",
            "transmission_bounces",
            "transparent_max_bounces",
            "volume_bounces",
            "caustics_reflective",
            "caustics_refractive",
        )
    ] == [0, 10, 1, 12, 4, 4, 12, 8, 2 if n in ("perfume", "crescent") else 0, True, True]
    os.environ.update(
        NB_PHYSICS_REFERENCE="0",
        NB_LEGACY_TRANSPORT="0",
        NB_PHYSICS_UNCLAMPED="0",
        NB_FILTER_GLOSSY="1",
        NB_CLAMP_INDIRECT="1",
        NB_VOLUME_GLOSSY_LIMIT="4",
    )


def cycles(plan):
    import ladder

    assert not ladder.product and ladder.directory == base / "ladder"
    for n, *_ in plan:
        align(n)
    ladder.run(plan)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "cycles":
        cycles([(n, int(i), int(cap), int(th)) for item in args for n, i, cap, th in [item.split(",")]])
    elif mode == "native":
        import trial

        tag = args.pop(0)
        for item in args:
            n, a, b, size, *frames = item.split(",")
            align(n)
            trial.run(tag, "study", n, int(a), int(b), int(size), list(map(int, frames)))
    elif mode == "windows":
        align("perfume")
        import windows

        windows.run(args[0])
    elif mode == "test":
        import regression

        for m in args[1:]:
            regression.run(args[0], m)
    elif mode == "blindref":
        import new_refs

        new_refs.run(1)
    else:
        raise ValueError(mode)
