"""Measure Cycles' actual height derivatives, with no external scene or textures.

Use a factory-startup background Blender process. Pass -- <results.json>.
Render an emission shader with normals encoded as positive EXR channels.
All probes are 96x96, one CPU sample. No color transform or denoising.
"""

import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
import OpenEXR


def measure(out):
    if bpy.data.filepath or not bpy.app.background:
        raise RuntimeError("requires a fresh background Blender process")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
    render = scene.render
    render.resolution_x = render.resolution_y = 96
    render.resolution_percentage = 100
    render.threads_mode = "FIXED"
    render.threads = 2
    render.image_settings.file_format = "OPEN_EXR"
    render.image_settings.color_depth = "32"
    render.image_settings.color_mode = "RGB"
    render.filepath = str(out)
    bpy.ops.object.camera_add(location=(0, 0, 3))
    scene.camera = bpy.context.object
    camera = scene.camera.data
    camera.lens = 50
    camera.sensor_width = 36
    camera.dof.focus_distance = 3
    camera.dof.aperture_fstop = 2.4
    bpy.ops.mesh.primitive_plane_add(size=10)
    plane = bpy.context.object
    mat = bpy.data.materials.new("quadratic")
    mat.use_nodes = True
    mat.displacement_method = "BUMP"
    plane.data.materials.append(mat)
    tree = mat.node_tree
    tree.nodes.clear()
    results = []

    def node(t):
        return tree.nodes.new("ShaderNode" + t)

    def connect(source, socket, target, index):
        tree.links.new(source.outputs[socket], target.inputs[index])

    def op(name, source, socket, constant=None):
        n = node("Math")
        n.operation = name
        connect(source, socket, n, 0)
        if constant is None:
            connect(source, socket, n, 1)
        else:
            n.inputs[1].default_value = constant
        return n

    def pixels():
        if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
            raise RuntimeError("probe did not render")
        with OpenEXR.File(render.filepath) as exr:
            return exr.channels()["RGB"].pixels.astype("d")

    geom = node("NewGeometry")
    xyz = node("SeparateXYZ")
    connect(geom, "Position", xyz, 0)
    height = op("MULTIPLY", op("MULTIPLY", xyz, "X"), 0, 5)
    bump = node("Bump")
    for key in ("Strength", "Distance", "Filter Width"):
        bump.inputs[key].default_value = 1
    connect(height, 0, bump, "Height")
    ns = node("SeparateXYZ")
    connect(bump, "Normal", ns, 0)
    rgb = node("CombineXYZ")
    connect(op("ADD", ns, "X", 1), 0, rgb, 0)
    connect(ns, "Z", rgb, 1)
    connect(op("ADD", xyz, "X", 2), 0, rgb, 2)
    emit = node("Emission")
    output = node("OutputMaterial")
    connect(rgb, 0, emit, "Color")
    connect(emit, 0, output, "Surface")

    # H=5X^2, so -Nx/Nz = 10X + 5 * (width * pixel_size / sqrt(2)).
    step = (
        camera.dof.focus_distance
        * camera.sensor_width
        / camera.lens
        / render.resolution_x
    )
    for auto in (False, True):
        if auto:
            connect(height, 0, output, "Displacement")
            connect(geom, "Normal", ns, 0)
        for near in (0.01, 2.0):
            camera.clip_start = near
            for dof in (False, True):
                camera.dof.use_dof = dof
                r, g, b = pixels()[44:52, 44:52].transpose(2, 0, 1)
                width = ((1 - r) / g - 10 * (b - 2)) * math.sqrt(2) / (5 * step)
                results.append(
                    {
                        "mode": "automatic" if auto else "explicit",
                        "near": near,
                        "dof": dof,
                        "measured": float(np.median(width)),
                        "expected": 0.1 if auto else 1.0,
                    }
                )

    # A scalar displacement H becomes (H,H,H) projected on N. For a
    # nested Bump -> Value, verify whether the inner bump is bypassed.
    camera.dof.use_dof = False
    camera.clip_start = 0.01
    for i in range(3):
        connect(op("ADD", ns, i, 1), 0, rgb, i)
    for nested in (False, True):
        if not nested:
            connect(xyz, "X", output, "Displacement")
        else:
            layer = op("MULTIPLY", bump, "Normal", 0)
            connect(xyz, "X", layer, 1)
            connect(layer, 0, output, "Displacement")
        for degrees in (0, -30, 30, 45, -60):
            angle = math.radians(degrees)
            plane.rotation_euler.y = angle
            s, c = math.sin(angle), math.cos(angle)
            normal = pixels()[46:50, 46:50] - 1
            gain = -(normal @ [c, 0, -s]) / (normal @ [s, 0, c]) / c
            expected = (s + c) ** 2 / 3 if nested else s + c
            results.append(
                {
                    "mode": "nested" if nested else "scalar",
                    "degrees": degrees,
                    "measured": float(gain.mean()),
                    "expected": expected,
                }
            )
    return results


if __name__ == "__main__":
    path = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        rows = measure(Path(directory) / "probe.exr")
    path.write_text(json.dumps(rows, indent=2))
    for row in rows:
        tol = 1e-5 if "degrees" in row else 0.001
        if not abs(row["measured"] - row["expected"]) < tol:
            raise ValueError(row)
    print(f"Verified {len(rows)} Cycles derivative measurements")
