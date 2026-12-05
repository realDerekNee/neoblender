import bpy
import math
from mathutils import Vector
from bpy_extras import anim_utils
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,.5))
box=bpy.context.object
box.name='Blue Box'
box.scale=(1.2,.8,1)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
mat=bpy.data.materials.new('Blue')
mat.use_nodes=True
bsdf=mat.node_tree.nodes.get('Principled BSDF')
bsdf.inputs['Base Color'].default_value=(.03,.2,.8,1)
bsdf.inputs['Roughness'].default_value=.3
box.data.materials.append(mat)
box.keyframe_insert(data_path='location',frame=1)
box.location.x=1
box.keyframe_insert(data_path='location',frame=10)
ad=box.animation_data
for f in anim_utils.action_get_channelbag_for_slot(ad.action,ad.action_slot).fcurves:
    for k in f.keyframe_points:k.interpolation='LINEAR'
bpy.ops.object.camera_add(location=(4,-4,3))
cam=bpy.context.object
cam.rotation_euler=(Vector((0,0,.5))-cam.location).to_track_quat('-Z','Y').to_euler()
bpy.context.scene.camera=cam
bpy.ops.object.light_add(type='AREA',location=(2,-3,5))
light=bpy.context.object
light.rotation_euler=(Vector((0,0,.5))-light.location).to_track_quat('-Z','Y').to_euler()
light.data.energy=400
light.data.shape='SQUARE'
light.data.size=3
bpy.context.scene.frame_end=10
