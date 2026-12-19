"""Try to populate a motion PSO using a smaller, pinned official file.

This job measures no images and cannot produce a benchmark row. Do not
change the actual 11_01_A motion-blur setting or its scene content.
"""

import re
import sys


def shader_keys(text, action):
    wanted = {"volume", "surface", "shadow"}
    found = {}
    pattern = (
        r"PSO_GENERIC\s*\|\s*\d+\s*\|\s*integrator_shade_(volume|surface|shadow)\s*\|[^|\n]*\|\s*"
        + re.escape(action)
        + r":\s*[^/\n]+/integrator_shade_\1/PSO_GENERIC/([A-F0-9]{32})\.bin"
    )
    for stage, key in re.findall(pattern, text):
        if found.setdefault(stage, key) != key:
            raise ValueError("cache changed mid-probe")
    if set(found) != wanted or len(set(found.values())) != 1:
        raise ValueError("incomplete or incompatible motion cache")
    return found["surface"]


if __name__ == "__main__" and "bpy" in sys.modules:
    import bpy

    sc = bpy.context.scene
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.kernel_optimization_level = "OFF"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "METAL"
    if not any(dev.use for dev in prefs.devices):
        raise RuntimeError("no GPU")
    prefs.metalrt = "ON"
    sc.cycles.device = "GPU"
    sc.cycles.samples = 1
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.render.use_motion_blur = True
    sc.render.resolution_percentage = 5
    sc.render.use_compositing = False
    if bpy.ops.render.render() != {"FINISHED"}:
        raise RuntimeError("no motion PSO")
elif __name__ == "__main__":
    import hashlib
    import json
    import os

    from official import asset, scripts_allowed
    from run import BLENDER, ROOT, guarded

    key = "junk"
    f = asset(key)
    with f.open("rb") as inp:
        if scripts_allowed(key, f, hashlib.file_digest(inp, "sha256").hexdigest()):
            raise RuntimeError("no rigs")
    if not re.fullmatch("[A-Za-z0-9-]+", sys.argv[1]):
        raise ValueError("tag")
    folder = ROOT / "r4" / sys.argv[1]
    folder.mkdir(parents=True, exist_ok=False)
    cmd = [
        BLENDER,
        "-b",
        "--factory-startup",
        "-Y",
        "-t",
        "6",
        "--debug-cycles",
        "--log-level",
        "trace",
        "--log",
        "cycles",
        "--python-exit-code",
        "1",
        str(f),
        "-P",
        __file__,
    ]
    stats = guarded(
        cmd,
        folder,
        watch_compiler=True,
        timeout=450,
        child_env=dict(
            os.environ,
            CYCLES_CONCURRENT_STATES_MAX="1048576",
            CYCLES_CONCURRENT_STATES_GROW_PERCENT="0",
        ),
    )
    (folder / "probe.json").write_text(json.dumps(stats))
    print(stats)
