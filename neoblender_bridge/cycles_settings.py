"""Export evaluated Cycles RNA as a Scene fragment.

blender -b -Y scene.blend -P neoblender_bridge/cycles_settings.py -- settings.json
The returned "cycles" object is also accepted by the native scene reader.
"""
import json
from pathlib import Path
import sys

PROPERTIES = (
    "max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces",
    "transparent_max_bounces", "volume_bounces", "sample_clamp_direct",
    "sample_clamp_indirect", "blur_glossy", "caustics_reflective", "caustics_refractive", "use_light_tree",
    "min_light_bounces", "min_transparent_bounces",
)


def read_cycles(scene):
    return {key: getattr(scene.cycles, key) for key in PROPERTIES if hasattr(scene.cycles, key)}


if __name__ == "__main__":
    import bpy
    target, = sys.argv[sys.argv.index("--") + 1:]
    Path(target).write_text(json.dumps({"cycles": read_cycles(bpy.context.scene)}, indent=2) + "\n")
