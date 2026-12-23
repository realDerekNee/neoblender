"""Compare missing IES photometry to constant emission in background Cycles.

Use a factory-startup Blender with -- <output.json>. The test creates its
own scene, runs on the CPU and never writes a .blend or edits an asset.
"""

import json
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
import OpenEXR


def measure(folder):
    if bpy.data.filepath or not bpy.app.background:
        raise RuntimeError("requires a fresh background Blender process")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 2
    scene.cycles.max_bounces = 0
    scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
    scene.cycles.light_sampling_threshold = 0.0
    render = scene.render
    render.resolution_x = render.resolution_y = 32
    render.resolution_percentage = 100
    render.threads_mode = "FIXED"
    render.threads = 2
    render.image_settings.file_format = "OPEN_EXR"
    render.image_settings.color_depth = "32"
    render.image_settings.color_mode = "RGB"
    render.filepath = str(folder / "light.exr")
    bpy.ops.object.camera_add(location=(0, 0, 2))
    scene.camera = bpy.context.object
    bpy.ops.mesh.primitive_plane_add(size=4)
    bpy.ops.object.light_add(type="POINT", location=(0.2, 0, 1))
    light = bpy.context.object.data
    light.energy = 0.5
    light.shadow_soft_size = 0.01
    light.use_nodes = True
    tree = light.node_tree
    emission = next(n for n in tree.nodes if n.type == "EMISSION")
    ies = tree.nodes.new("ShaderNodeTexIES")
    ies.mode = "EXTERNAL"
    ies.filepath = str(folder / "absent.ies")
    assert not Path(ies.filepath).exists()
    strength = emission.inputs["Strength"]

    def pixels():
        bpy.ops.render.render(write_still=True)
        with OpenEXR.File(render.filepath) as image:
            return image.channels()["RGB"].pixels.copy()

    rows = []
    for value in (0.01, 0.035):
        ies.inputs["Strength"].default_value = value
        link = tree.links.new(ies.outputs[0], strength)
        profile = pixels()
        tree.links.remove(link)
        strength.default_value = value
        scalar = pixels()
        strength.default_value = 100 * value
        expected = pixels()
        if scalar.min() <= 0 or not np.allclose(profile, expected, rtol=1e-5, atol=1e-8):
            raise ValueError("missing IES fallback changed")
        rows.append(
            dict(
                strength=value,
                ratio=float(profile.mean() / scalar.mean()),
                max_error=float(np.max(np.abs(expected - profile))),
            )
        )
    return rows


if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        rows = measure(Path(directory))
    out.write_text(json.dumps(rows, indent=2))
    print("Verified missing IES", rows)
