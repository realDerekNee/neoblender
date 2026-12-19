"""Create a portable two-layer scene to exercise actual Blender depsgraph and passes."""

import sys
from pathlib import Path

import bpy
from mathutils import Vector

s = bpy.context.scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
s.render.engine = "CYCLES"
s.cycles.samples = 16
s.cycles.use_denoising = False
s.render.film_transparent = True
s.render.resolution_x = 192
s.render.resolution_y = 108
s.render.resolution_percentage = 100
s.render.use_compositing = True
s.world.node_tree.nodes["Background"].inputs[0].default_value = (0.13, 0.17, 0.23, 1)
s.world.node_tree.nodes["Background"].inputs[1].default_value = 0.45
back, front = [bpy.data.collections.new(k) for k in ("Backdrop", "Subjects")]
for c in (back, front):
    s.collection.children.link(c)


def move(collection):
    obj = bpy.context.object
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    collection.objects.link(obj)
    return obj


def surface(collection, name, color, metal=0, transmission=0, emission=0):
    o = move(collection)
    o.name = name
    mat = bpy.data.materials.new(name + " Paint")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = 0.24
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Transmission Weight"].default_value = transmission
    bsdf.inputs["Emission Color"].default_value = (*color, 1)
    bsdf.inputs["Emission Strength"].default_value = emission
    o.data.materials.append(mat)
    return o


bpy.ops.object.camera_add(location=(0, -9, 3))
s.camera = bpy.context.object
s.camera.rotation_euler = (Vector((0, 0, 1)) - s.camera.location).to_track_quat("-Z", "Y").to_euler()
bpy.ops.object.light_add(type="AREA", location=(-2, -3, 6))
lamp = bpy.context.object
lamp.rotation_euler = (Vector((0, 0, 0)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
lamp.data.energy = 480
lamp.data.shape = "SQUARE"
lamp.data.size = 3
bpy.ops.mesh.primitive_plane_add(size=30)
floor = surface(back, "Floor", (0.18, 0.32, 0.47))
for j, (name, color, metal, transmission, emit) in enumerate(
    [
        ("Clay", (0.65, 0.12, 0.03), 0, 0, 0),
        ("Chrome", (0.7, 0.7, 0.8), 1, 0, 0),
        ("Glass", (0.65, 0.98, 0.98), 0, 1, 0),
        ("Lantern", (1, 0.45, 0.12), 0, 0, 2),
    ]
):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32, ring_count=16, radius=0.69, location=((j - 1.5) * 1.55, 0, 0.74)
    )
    o = surface(front, name, color, metal, transmission, emit)
    bpy.ops.object.shade_smooth()
    o.pass_index = j + 1
    if j == 0:
        for f, x in ((0, -2.5), (1, -2.325), (2, -2.15)):
            o.location.x = x
            o.keyframe_insert(data_path="location", frame=f)
s.frame_set(1)
a = s.view_layers[0]
a.name = "Ground"
b = s.view_layers.new("Hero")
a.layer_collection.children[front.name].exclude = True
b.layer_collection.children[back.name].indirect_only = True
for v in (a, b):
    for name in (
        "z",
        "normal",
        "vector",
        "position",
        "diffuse_direct",
        "diffuse_indirect",
        "diffuse_color",
        "glossy_direct",
        "glossy_indirect",
        "glossy_color",
        "transmission_direct",
        "transmission_indirect",
        "transmission_color",
        "emit",
        "environment",
        "object_index",
        "material_index",
        "cryptomatte_object",
        "cryptomatte_material",
        "cryptomatte_asset",
    ):
        setattr(v, "use_pass_" + name, True)
    v.cycles.denoising_store_passes = True
    v.cycles.use_pass_volume_direct = True
    v.cycles.use_pass_volume_indirect = True
    v.pass_cryptomatte_depth = 6
tree = bpy.data.node_groups.new("Layer merge", "CompositorNodeTree")
s.compositing_node_group = tree
tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
output = tree.nodes.new("NodeGroupOutput")
over = tree.nodes.new("CompositorNodeAlphaOver")
for v, socket in [(a, "Background"), (b, "Foreground")]:
    node = tree.nodes.new("CompositorNodeRLayers")
    node.scene = s
    node.layer = v.name
    tree.links.new(node.outputs["Image"], over.inputs[socket])
tree.links.new(over.outputs[0], output.inputs[0])
bpy.ops.wm.save_as_mainfile(filepath=str(Path(sys.argv[sys.argv.index("--") + 1]).resolve()))
