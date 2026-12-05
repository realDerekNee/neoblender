import bpy
from mathutils import Matrix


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
scene.frame_start, scene.frame_end = 0, 40

arm_data = bpy.data.armatures.new("arm")
arm = bpy.data.objects.new("arm", arm_data)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='EDIT')
eb = arm_data.edit_bones
base = eb.new("base"); base.head = (0, 0, 0); base.tail = (0, 0, 0.4)
upper = eb.new("upper"); upper.head = (0, 0, 0.4); upper.tail = (0, 0, 1.2); upper.parent = base; upper.use_connect = True
fore = eb.new("forearm"); fore.head = (0, 0, 1.2); fore.tail = (0, 0.7, 1.2); fore.parent = upper; fore.use_connect = True
bpy.ops.object.mode_set(mode='OBJECT')

target = bpy.data.objects.new("ik_target", None)
scene.collection.objects.link(target)
ik = arm.pose.bones["forearm"].constraints.new('IK')
ik.target = target
ik.chain_count = 2  # upper + forearm; base stays upright

target.location = (0, 0.7, 1.2)
target.keyframe_insert("location", frame=0)
target.location = (0.5, 0.5, 0.6)
target.keyframe_insert("location", frame=40)
make_linear(target)
scene.frame_set(0)
bpy.context.view_layer.update()

def link(name, prim, bone, center, **kw):
    getattr(bpy.ops.mesh, prim)(**kw)
    ob = bpy.context.active_object
    ob.name = name
    ob.parent = arm
    ob.parent_type = 'BONE'
    ob.parent_bone = bone
    bpy.context.view_layer.update()
    ob.matrix_world = Matrix.Translation(center)  # keep the world placement, relative to the bone
    return ob

link("base_link", "primitive_cylinder_add", "base", (0, 0, 0.2), vertices=32, radius=0.15, depth=0.4)
up = link("upper_link", "primitive_cube_add", "upper", (0, 0, 0.8), size=1.0)
up.scale = (0.12, 0.12, 0.8)
fl = link("forearm_link", "primitive_cube_add", "forearm", (0, 0.35, 1.2), size=1.0)
fl.scale = (0.1, 0.7, 0.1)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
