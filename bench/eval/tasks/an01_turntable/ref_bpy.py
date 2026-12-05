import bpy, math


def make_linear(ob):
    """Blender 5.x layered actions: set every key of the object's action to LINEAR."""
    from bpy_extras import anim_utils
    ad = ob.animation_data
    cb = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)
    for fc in cb.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start, scene.frame_end = 0, 120

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.1))
bar = bpy.context.active_object
bar.scale = (1.0, 0.3, 0.2)
bpy.ops.object.transform_apply(scale=True)
bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.1, depth=0.4, location=(0.4, 0, 0.4))
cyl = bpy.context.active_object
# join into one rigid object whose origin stays at the world origin
bpy.ops.object.select_all(action='DESELECT')
cyl.select_set(True)
bar.select_set(True)
bpy.context.view_layer.objects.active = bar
bpy.ops.object.join()
piece = bpy.context.active_object
piece.name = "piece"

piece.rotation_euler = (0, 0, 0)
piece.keyframe_insert("rotation_euler", index=2, frame=0)
piece.rotation_euler = (0, 0, 2 * math.pi)
piece.keyframe_insert("rotation_euler", index=2, frame=120)
make_linear(piece)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
