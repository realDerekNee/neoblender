"""Independent, analytic alpha sheet. No fog, denoiser, hand-drawn masks or saved scene."""

import math, sys, json
from pathlib import Path
import numpy as np, bpy, OpenImageIO as oiio
from mathutils import Vector

target = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.world = bpy.data.worlds.new("black")
sc.world.color = (0, 0, 0)
sc.world.use_nodes = True
bg = next(x for x in sc.world.node_tree.nodes if x.type == "BACKGROUND")
bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
bg.inputs["Strength"].default_value = 0
sc.cycles.device = "CPU"
sc.cycles.samples = 512
sc.cycles.use_adaptive_sampling = False
sc.cycles.use_denoising = False
sc.cycles.blur_glossy = 0
sc.cycles.max_bounces = 2
sc.cycles.seed = 111
sc.render.resolution_x = 24
sc.render.resolution_y = 24
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_depth = "32"
sc.render.image_settings.color_mode = "RGB"
sc.render.use_persistent_data = True


def sheet(name, size, x, angle, mirror):
    bpy.ops.mesh.primitive_plane_add(
        size=size, location=(x, 0, 0), rotation=(0, math.radians(angle), 0)
    )
    obj = bpy.context.object
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    node = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    node.inputs["Base Color"].default_value = (1, 1, 1, 1)
    node.inputs["IOR"].default_value = 1.5 if mirror else 1.0
    node.inputs["Metallic"].default_value = float(mirror)
    node.inputs["Roughness"].default_value = 0.001 if mirror else 0.5
    obj.data.materials.append(mat)
    return obj, node


bounce, _ = sheet("bounce", 1.3, 0, 45, True)
receiver, n = sheet("diffuse", 4, 3, -90, False)
bpy.ops.object.light_add(type="SUN", location=(0, 0, 2))
lamp = bpy.context.object
lamp.rotation_euler = Vector((1.0, 0.0, -0.5)).to_track_quat("-Z", "Y").to_euler()
lamp.data.angle = 0.0
lamp.data.energy = 3 * math.pi * math.sqrt(1.25)
bpy.ops.object.camera_add()
camera = bpy.context.object
sc.camera = camera
camera.data.lens = 240
report = []
for indirect in (False, True):
    bounce.hide_render = not indirect
    camera.location = (0, -0.01, 4) if indirect else (-2, 0, 0)
    camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
    for limit in [0, 1]:
        sc.cycles.sample_clamp_indirect = limit
        sc.cycles.sample_clamp_direct = limit
        for alpha in (0.125, 0.5, 1.0):
            n.inputs["Alpha"].default_value = alpha
            dest = target / f"control-{int(indirect)}-{limit}-{alpha}.exr"
            sc.render.filepath = str(dest)
            assert "FINISHED" in bpy.ops.render.render(write_still=True)
            im = oiio.ImageInput.open(str(dest))
            a = im.read_image(0, 0, 0, 3, oiio.FLOAT)
            im.close()
            assert a.shape == (24, 24, 3) and np.isfinite(a).all()
            report.append(
                dict(
                    mirror=int(indirect),
                    cap=limit,
                    alpha=alpha,
                    cycles=a[6:18, 6:18].mean(dtype=float),
                )
            )
(target / "control-sheet.json").write_text(json.dumps(report, indent=1) + "\n")
print("CONTROL_READY", flush=True)
