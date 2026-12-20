"""Blender --background --factory-startup --python-exit-code 2 --python paired_cycles.py -- PLAN."""
import bpy, sys, json, mathutils, numpy as np, time
from pathlib import Path

path = Path(sys.argv[sys.argv.index('--')+1])
job = json.loads(path.read_text())
manifest = {}
for name, v in job['cases'].items():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    devices = []
    if job.get('metal',False):
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'METAL'
        prefs.refresh_devices()
        for dev in prefs.devices:
            dev.use = dev.type == 'METAL'
            if dev.use:
                devices.append(dev.name)
        if len(devices) != 1:
            raise RuntimeError(('Expected one Metal device', devices))
        s.cycles.device = 'GPU'
        if s.cycles.device != 'GPU':
            raise RuntimeError('GPU setting rejected')
    else:
        s.cycles.device = 'CPU'

    s.render.threads_mode = 'FIXED'
    s.render.threads = 5
    settings = dict(job['cycles'], samples=v['spp'], seed=v['seed'])
    if job.get('profile') == 'product':
        settings.update(v.get('cycles', {}))
    for key, value in settings.items():
        setattr(s.cycles, key, value)
    actual = {k:getattr(s.cycles,k) for k in settings}
    if actual != settings:
        raise RuntimeError((settings, actual))
    s.render.resolution_x, s.render.resolution_y = v['w'], v['h']
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = 'OPEN_EXR'
    s.render.image_settings.color_depth = '32'
    s.render.image_settings.color_mode = 'RGB'
    s.world = bpy.data.worlds.new('World')
    s.world.use_nodes = True
    bg = s.world.node_tree.nodes.get('Background')
    # Avoid the color socket UI range for the 100x HDR world.
    radiance = v['world']['bg_color']
    assert radiance[0] == radiance[1] == radiance[2]
    bg.inputs[0].default_value = [1]*4
    bg.inputs[1].default_value = radiance[0] * v['world']['strength']
    def add(k, data):
        ob = bpy.data.objects.new(k, data)
        s.collection.objects.link(ob)
        return ob
    for k, obj in v['objects'].items():
        mesh = bpy.data.meshes.new(k)
        mesh.from_pydata(obj['vertices'], [], obj['faces'])
        mesh.update()
        add(k, mesh)
        m = obj['material']
        mat = bpy.data.materials.new(k)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        nodes.clear()
        if m.get('alpha') == 0:
            bsdf = nodes.new('ShaderNodeBsdfTransparent')
        elif m['transmission']:
            bsdf = nodes.new('ShaderNodeBsdfGlass')
            bsdf.inputs['IOR'].default_value = m['ior']
            bsdf.distribution = 'MULTI_GGX'
        elif m['metallic']:
            bsdf = nodes.new('ShaderNodeBsdfAnisotropic')
        else:
            assert m['ior']==1 and not m['clearcoat']
            bsdf = nodes.new('ShaderNodeBsdfDiffuse')
        bsdf.inputs['Color'].default_value = m['base_color']+[1]
        if 'Roughness' in bsdf.inputs:
            bsdf.inputs['Roughness'].default_value = m['roughness'] if m['metallic'] or m['transmission'] else 0.
        mat.node_tree.links.new(bsdf.outputs[0], nodes.new('ShaderNodeOutputMaterial').inputs[0])
        mesh.materials.append(mat)
    for item in v['lights']:
        q = item['kind']
        assert q['type']=='area' and q['size'][0]==q['size'][1] and q['position'][:2]==q['target'][:2]
        assert q['position'][2] > q['target'][2]
        light = bpy.data.lights.new(item['id'], 'AREA')
        light.energy, light.color = item['energy'], item['color']
        light.shape, light.size = 'SQUARE', q['size'][0]
        add(item['id'], light).location = q['position']
    camera = v['camera']
    cam = bpy.data.cameras.new('Audit')
    cam.sensor_fit = 'HORIZONTAL'
    cam.sensor_width, cam.lens = camera['sensor_width_mm'], camera['lens_mm']
    s.camera = add('Audit',cam)
    s.camera.location = camera['position']
    z = (s.camera.location - mathutils.Vector(camera['target'])).normalized()
    x = mathutils.Vector(camera['up']).cross(z).normalized()
    s.camera.rotation_euler = mathutils.Matrix((x,z.cross(x),z)).transposed().to_euler()
    dest = path.with_name(name+'.exr')
    s.render.filepath = str(dest)
    durations = []
    repeats = job.get('repeats',0)
    if repeats:
        for i in range(repeats+1):
            start = time.perf_counter()
            status = bpy.ops.render.render(write_still=False)
            elapsed = time.perf_counter()-start
            if status != {'FINISHED'}:
                raise RuntimeError(status)
            if i:
                durations.append(elapsed)
        bpy.data.images['Render Result'].save_render(str(dest),scene=s)
    else:
        bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(str(dest), check_existing=False)
    a = np.array(im.pixels[:], np.float32).reshape(v['h'],v['w'],4)[::-1,:,:3]
    if not np.isfinite(a).all() or (a.mean()<=0 and not (v.get('expect_black') and np.all(a==0))):
        raise ValueError(name)
    a.astype('<f4').tofile(dest.with_suffix('.f32'))
    manifest[name] = dict(blender=bpy.app.version_string, settings=actual, mean=float(a.mean()))
    if 'metal' in job:
        manifest[name].update(devices=devices, seconds=durations)
    print('PAIR',name, float(a.mean()))
path.with_name('actual.json').write_text(json.dumps(manifest, indent=2))
