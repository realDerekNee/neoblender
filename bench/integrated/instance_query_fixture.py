"""Create tiny, original, linked-mesh fixtures for an instanced AO/bevel smoke test.

Run with Blender -b --factory-startup -P instance_query_fixture.py -- <empty-dir>.
Use the same capture and trace entry points for each file. At fixed seed, both
changes must affect the film and each cube trace must report material_queries.
The independent alpha fixture should yield exactly 1/4 on the camera AO,
alpha and red emission planes at every interior pixel, even at one sample.
The other pairs isolate diffuse versus specular normals, SSS weights,
transparent path depth and the world scale of a procedural bump map.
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

    # Two distances on identical directions. A single nearest-intersection
    # lookup must reproduce two independent radius tests.
    occlusion.only_local = False
    bevel.inputs["Radius"].default_value = 0.18
    short = tree.nodes.new("ShaderNodeAmbientOcclusion")
    short.samples = occlusion.samples
    short.inputs["Distance"].default_value = 0.25
    normal = tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
    tree.links.new(normal, occlusion.inputs["Normal"])
    tree.links.new(normal, short.inputs["Normal"])
    multiply = tree.nodes.new("ShaderNodeVectorMath")
    multiply.operation = "MULTIPLY"
    tree.links.new(short.outputs["Color"], multiply.inputs[0])
    tree.links.new(occlusion.outputs["Color"], multiply.inputs[1])
    tree.links.new(multiply.outputs[0], bsdf.inputs["Base Color"])
    dest = folder / "paired.blend"
    if bpy.ops.wm.save_as_mainfile(filepath=str(dest), copy=True) != {"FINISHED"}:
        raise RuntimeError(str(dest))


def create_alpha(folder):
    """Unoccluded, emissive front layer on a transparent film."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.film_transparent = True
    scene.render.resolution_x = 320
    scene.render.resolution_y = 180
    scene.render.resolution_percentage = 100
    scene.cycles.max_bounces = 3
    scene.world = bpy.data.worlds.new("Black")
    scene.world.color = (0, 0, 0)
    bpy.ops.object.camera_add(location=(0, 0, 5))
    scene.camera = bpy.context.object
    bpy.ops.mesh.primitive_plane_add(size=20)
    mat = bpy.data.materials.new("Quarter coverage")
    mat.use_nodes = True
    bpy.context.object.data.materials.append(mat)
    tree = mat.node_tree
    em = tree.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1, 0, 0, 1)
    tr = tree.nodes.new("ShaderNodeBsdfTransparent")
    mix = tree.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.25
    tree.links.new(tr.outputs[0], mix.inputs[1])
    tree.links.new(em.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes.get("Material Output").inputs["Surface"])
    dest = folder / "alpha.blend"
    if bpy.ops.wm.save_as_mainfile(filepath=str(dest), copy=True) != {"FINISHED"}:
        raise RuntimeError(str(dest))


def create_mixed(folder):
    """AO must ignore specular bump. Black diffusion must not move another leaf."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = 320, 180
    scene.render.resolution_percentage = 100
    scene.cycles.max_bounces = 3
    scene.world = bpy.data.worlds.new("World")
    scene.world.color = (0.2, 0.2, 0.2)
    bpy.ops.object.camera_add(location=(0, 0, 5))
    scene.camera = bpy.context.object
    bpy.ops.mesh.primitive_plane_add(size=20)
    mat = bpy.data.materials.new("Mixed")
    mat.use_nodes = True
    bpy.context.object.data.materials.append(mat)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1, 0, 0.5))
    wall = bpy.data.materials.new("Wall")
    wall.use_nodes = True
    bpy.context.object.data.materials.append(wall)
    tree = mat.node_tree
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    add = tree.nodes.new("ShaderNodeAddShader")
    tree.links.new(diffuse.outputs[0], add.inputs[0])
    tree.links.new(add.outputs[0], tree.nodes.get("Material Output").inputs["Surface"])
    glossy = tree.nodes.new("ShaderNodeBsdfAnisotropic")
    normal = tree.nodes.new("ShaderNodeCombineXYZ")
    normal.inputs["Z"].default_value = 0.25
    tree.links.new(normal.outputs[0], glossy.inputs["Normal"])
    tree.links.new(glossy.outputs[0], add.inputs[1])

    def save(name):
        dest = folder / (name + ".blend")
        if bpy.ops.wm.save_as_mainfile(filepath=str(dest), copy=True) != {"FINISHED"}:
            raise RuntimeError(str(dest))

    for name, direction in (("toward", 1.0), ("away", -1.0)):
        normal.inputs["X"].default_value = direction
        save(name)
    sss = tree.nodes.new("ShaderNodeSubsurfaceScattering")
    sss.falloff = "RANDOM_WALK"
    sss.inputs["Color"].default_value = (0, 0, 0, 1)
    tree.links.new(sss.outputs[0], add.inputs[1])
    for name, scale in (("short", 0.001), ("wide", 4.0)):
        sss.inputs["Scale"].default_value = scale
        save(name)


def create_shadow_budget(folder):
    """The receiver sees one camera crossing and two more on the path to the sun."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x, scene.render.resolution_y = 320, 180
    scene.render.resolution_percentage = 100
    scene.cycles.max_bounces = 3
    scene.world = bpy.data.worlds.new("Black")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.0
    bpy.ops.object.camera_add(location=(0, 0, 5))
    scene.camera = bpy.context.object
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 4))
    bpy.context.object.data.energy = 3
    bpy.ops.mesh.primitive_plane_add(size=20)
    base = bpy.data.materials.new("Receiver")
    base.use_nodes = True
    bpy.context.object.data.materials.append(base)
    veil = bpy.data.materials.new("Clear")
    veil.use_nodes = True
    tree = veil.node_tree
    tr = tree.nodes.new("ShaderNodeBsdfTransparent")
    tree.links.new(tr.outputs[0], tree.nodes.get("Material Output").inputs["Surface"])
    for z in (1, 2):
        bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, z))
        bpy.context.object.visible_camera = z == 2
        bpy.context.object.data.materials.append(veil)
    for cap in (2, 3):
        scene.cycles.transparent_max_bounces = cap
        dest = folder / f"budget{cap}.blend"
        if bpy.ops.wm.save_as_mainfile(filepath=str(dest), copy=True) != {"FINISHED"}:
            raise RuntimeError(str(dest))


def create_scaled_bump(folder):
    """World units change, but a pixel covers exactly the same texture domain."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x, scene.render.resolution_y = 320, 180
    scene.render.resolution_percentage = 100
    scene.cycles.max_bounces = 1
    scene.world = bpy.data.worlds.new("Black")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0
    bpy.ops.object.camera_add(location=(0, 0, 5))
    scene.camera = bpy.context.object
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 3))
    bpy.context.object.rotation_euler.y = 0.7
    bpy.context.object.data.energy = 3
    bpy.ops.mesh.primitive_plane_add(size=8)
    plane = bpy.context.object
    mat = bpy.data.materials.new("Bumped diffuse")
    mat.use_nodes = True
    plane.data.materials.append(mat)
    tree = mat.node_tree
    coord = tree.nodes.new("ShaderNodeTexCoord")
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 100
    bump = tree.nodes.new("ShaderNodeBump")
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    tree.links.new(coord.outputs["Generated"], noise.inputs["Vector"])
    tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], diffuse.inputs["Normal"])
    tree.links.new(diffuse.outputs[0], tree.nodes.get("Material Output").inputs["Surface"])
    for scale in (1, 4):
        plane.scale = (scale,) * 3
        scene.camera.location.z = 5 * scale
        bump.inputs["Distance"].default_value = 0.04 * scale
        dest = folder / f"bump{scale}.blend"
        if bpy.ops.wm.save_as_mainfile(filepath=str(dest), copy=True) != {"FINISHED"}:
            raise RuntimeError(str(dest))


if __name__ == "__main__":
    path = Path(sys.argv[-1]).resolve()
    create(path)
    create_alpha(path)
    create_mixed(path)
    create_shadow_budget(path)
    create_scaled_bump(path)
