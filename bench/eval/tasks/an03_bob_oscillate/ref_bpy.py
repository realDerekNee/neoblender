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

bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.3, depth=0.1, location=(0, 0, 0.05))
bpy.context.active_object.name = "stand"
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.15, location=(0, 0, 1.0))
ball = bpy.context.active_object
ball.name = "ball"

for f in range(0, 121):
    ball.location.z = 1.0 + 0.25 * math.sin(2 * math.pi * f / 60)
    ball.keyframe_insert("location", index=2, frame=f)
make_linear(ball)
scene.frame_set(0)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
