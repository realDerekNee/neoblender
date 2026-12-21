"""Create tiny, original, linked-mesh fixtures for an instanced AO/bevel smoke test.

Run with Blender -b --factory-startup -P instance_query_fixture.py -- <empty-dir>.
Use the same capture and trace entry points for each file. At fixed seed, both
changes must affect the film and each trace must report material_queries.
"""
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def create(folder):
    if not folder.is_dir() or any(folder.iterdir()):
        raise RuntimeError("fixture output directory must exist and be empty")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = 320
    scene.render.resolution_y = 180
    scene.render.resolution_percentage = 100
    scene.cycles.max_bounces = 3
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.3
    bpy.ops.object.camera_add(location=(4.4, -8, 4.1))
    camera = scene.camera = bpy.context.object
    camera.rotation_euler = (Vector((0, 0, 0.7)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.object.light_add(type="AREA", location=(-2, -2, 5))
    light = bpy.context.object
    light.data.shape = "DISK"
    light.data.size = 3
    light.data.energy = 450
    bpy.ops.mesh.primitive_cube_add(size=1.6, location=(-0.84, 0, 0.8))
    cube = bpy.context.object
    mat = bpy.data.materials.new("Queries")
    mat.use_nodes = True
    cube.data.materials.append(mat)
    other = cube.copy()
    other.location.x = 0.84
    other.scale.z = 1.15
    other.location.z = 0.92
    scene.collection.objects.link(other)
    tree = mat.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    occlusion = tree.nodes.new("ShaderNodeAmbientOcclusion")
    occlusion.inputs["Distance"].default_value = 1.2
    occlusion.samples = 8
    bevel = tree.nodes.new("ShaderNodeBevel")
    bevel.inputs["Radius"].default_value = 0.18
    bevel.samples = 8
    tree.links.new(occlusion.outputs["Color"], bsdf.inputs["Base Color"])
    tree.links.new(bevel.outputs["Normal"], bsdf.inputs["Normal"])
    bpy.ops.mesh.primitive_plane_add(size=14)
    floor = bpy.data.materials.new("Floor")
    floor.use_nodes = True
    bpy.context.object.data.materials.append(floor)
    for name, local, radius in (("global", False, 0.18), ("local", True, 0.18), ("narrow", True, 0.01)):
        occlusion.only_local = local
        bevel.inputs["Radius"].default_value = radius
        dest = folder / (name + ".blend")
        if bpy.ops.wm.save_as_mainfile(filepath=str(dest), copy=True) != {"FINISHED"}:
            raise RuntimeError(str(dest))


if __name__ == "__main__":
    create(Path(sys.argv[-1]).resolve())
