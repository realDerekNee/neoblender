"""Run inside Blender background mode, writing untonemapped RGB floats."""
import bpy, sys, json, numpy as np, mathutils
from pathlib import Path
root=Path('.audit').resolve()
v=json.loads((root/'inputs.json').read_text())['cases']['cornell']
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.render.engine='CYCLES'
s.cycles.device='CPU'
s.render.threads_mode='FIXED'
s.render.threads=6
s.cycles.samples=2048
s.cycles.use_denoising=False
s.cycles.use_adaptive_sampling=False
s.cycles.max_bounces=12
s.cycles.diffuse_bounces=4
s.cycles.sample_clamp_direct=0
s.cycles.sample_clamp_indirect=0
s.cycles.pixel_filter_type='BLACKMAN_HARRIS'
s.render.filter_size=1.5
s.render.resolution_x=v['w']
s.render.resolution_y=v['h']
s.render.resolution_percentage=100
s.render.image_settings.file_format='OPEN_EXR'
s.render.image_settings.color_depth='32'
s.render.image_settings.color_mode='RGB'
def add(name,data):
    ob=bpy.data.objects.new(name,data)
    s.collection.objects.link(ob)
    return ob
for k,m in v['objects'].items():
    mesh=bpy.data.meshes.new(k)
    mesh.from_pydata(m['vertices'],[],m['faces'])
    mesh.update()
    add(k,mesh)
    mat=bpy.data.materials.new(k)
    mat.use_nodes=True
    nodes=mat.node_tree.nodes
    nodes.clear()
    bsdf=nodes.new('ShaderNodeBsdfDiffuse')
    bsdf.inputs['Color'].default_value=m['material']['base_color']+[1]
    bsdf.inputs['Roughness'].default_value=0
    mat.node_tree.links.new(bsdf.outputs[0],nodes.new('ShaderNodeOutputMaterial').inputs[0])
    mesh.materials.append(mat)
for item in v['lights']:
    light=bpy.data.lights.new('Ceiling','AREA')
    light.energy=item['energy']
    light.shape='SQUARE'
    light.size=item['kind']['size'][0]
    add('Ceiling',light).location=item['kind']['position']
cam=bpy.data.cameras.new('Audit')
cam.sensor_width=v['camera']['sensor_width_mm']
cam.lens=v['camera']['lens_mm']
s.camera=add('Audit',cam)
s.camera.location=v['camera']['position']
s.camera.rotation_euler=(mathutils.Vector(v['camera']['target'])-s.camera.location).to_track_quat('-Z','Y').to_euler()
for seed in (233,9941):
    s.cycles.seed=seed
    path=root/f'cornell-{seed}.exr'
    s.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)
    im=bpy.data.images.load(str(path),check_existing=False)
    a=np.array(im.pixels[:],np.float32).reshape(v['h'],v['w'],4)[::-1,:,:3]
    assert np.isfinite(a).all() and a.mean()>0
    a.tofile(path.with_suffix('.f32'))
    print('REFERENCE',bpy.app.version_string,seed,s.cycles.samples,a.mean(),a.max())
