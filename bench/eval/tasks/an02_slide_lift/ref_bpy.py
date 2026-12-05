import bpy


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
scene.frame_start, scene.frame_end = 0, 60

bpy.ops.mesh.primitive_cube_add(size=0.3, location=(-1, 0, 0.15))
block = bpy.context.active_object
block.name = "block"

for frame, loc in [(0, (-1, 0, 0.15)), (40, (1, 0, 0.15)), (60, (1, 0, 0.65))]:
    block.location = loc
    block.keyframe_insert("location", frame=frame)
make_linear(block)
scene.frame_set(0)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
