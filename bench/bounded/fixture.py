"""Small deferred-light regression fixture for Blender's export-only path."""
import sys
import bpy
from mathutils import Vector

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.render.resolution_x = 256
scene.render.resolution_y = 144
scene.render.resolution_percentage = 100
scene.cycles.max_bounces = 3
scene.cycles.transparent_max_bounces = 12
scene.cycles.pixel_filter_type = 'BLACKMAN_HARRIS'
scene.cycles.filter_width = 1.5
cam = scene.camera
cam.location = (0, -6, 1)
cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
light = bpy.data.objects['Light']
light.location = (1, -3, 3)
light.data.energy = 600
# Five transparent intersections force a second checkpoint while the
# rest of the image has short walks. Several rows straddle the boundary.
mat = bpy.data.materials.new("Filter")
mat.use_nodes = True
tree = mat.node_tree
glass = tree.nodes.new("ShaderNodeBsdfTransparent")
glass.inputs[0].default_value = (0.92, 0.97, 1.0, 1.0)
tree.links.new(glass.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
for i in range(5):
    bpy.ops.mesh.primitive_plane_add(size=1.3, location=(0.3, -1.25-i*0.2, 0.4),
                                    rotation=(1.5707963268, 0, 0))
    bpy.context.object.data.materials.append(mat)
bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0, 0, -1.1))
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
