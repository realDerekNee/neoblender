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
scene.render.fps = 24
scene.frame_start, scene.frame_end = 0, 96

bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0, 0, 0.25))
bpy.context.active_object.name = "block"

target = bpy.data.objects.new("cam_target", None)
target.location = (0, 0, 0.25)
scene.collection.objects.link(target)
pivot = bpy.data.objects.new("orbit_pivot", None)
scene.collection.objects.link(pivot)

cd = bpy.data.cameras.new("hero")
cd.lens = 35
cam = bpy.data.objects.new("hero", cd)
scene.collection.objects.link(cam)
cam.parent = pivot
cam.location = (4, 0, 1.5)
track = cam.constraints.new('TRACK_TO')
track.target = target
track.track_axis = 'TRACK_NEGATIVE_Z'
track.up_axis = 'UP_Y'
scene.camera = cam

pivot.rotation_euler = (0, 0, 0)
pivot.keyframe_insert("rotation_euler", index=2, frame=0)
pivot.rotation_euler = (0, 0, 2 * math.pi)
pivot.keyframe_insert("rotation_euler", index=2, frame=96)
make_linear(pivot)
scene.frame_set(0)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
