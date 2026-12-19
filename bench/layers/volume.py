"""Make a lit scatter slab and a separate emissive box with no surface closure."""

import sys
from pathlib import Path

import bpy
from mathutils import Vector

scene = bpy.context.scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
scene.render.engine = "CYCLES"
scene.cycles.samples = 128
scene.cycles.volume_bounces = 3
scene.cycles.use_denoising = False
scene.render.resolution_x = 128
scene.render.resolution_y = 72
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.use_compositing = False
scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
layer = scene.view_layers[0]
layer.name = "Fog"
layer.use_pass_emit = True
layer.cycles.use_pass_volume_direct = True
layer.cycles.use_pass_volume_indirect = True
bpy.ops.object.camera_add(location=(0, -7, 2.0))
scene.camera = bpy.context.object
scene.camera.rotation_euler = (Vector((0, 0, 0)) - scene.camera.location).to_track_quat("-Z", "Y").to_euler()
bpy.ops.object.light_add(type="AREA", location=(-1.2, -2, 3))
lamp = bpy.context.object
lamp.rotation_euler = (Vector((-1.2, 0, 0)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
lamp.data.energy = 160
lamp.data.size = 2.5
for pos, kind in [(-1.1, "VolumeScatter"), (1.1, "Emission")]:
    bpy.ops.mesh.primitive_cube_add(size=1.85, location=(pos, 0, 0))
    obj = bpy.context.object
    obj.name = kind
    mat = bpy.data.materials.new(kind)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    shader = tree.nodes.new("ShaderNode" + kind)
    if kind == "VolumeScatter":
        shader.inputs["Density"].default_value = 0.82
        shader.inputs["Color"].default_value = (0.75, 0.8, 1, 1)
    else:
        shader.inputs["Strength"].default_value = 0.14
        shader.inputs["Color"].default_value = (0.8, 0.3, 0.1, 1)
    tree.links.new(shader.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"])
    obj.data.materials.append(mat)
bpy.ops.wm.save_as_mainfile(filepath=str(Path(sys.argv[sys.argv.index("--") + 1]).resolve()))
