"""Diagnostic Blender worker. Run only under the shared GPU lock. Sources stay read-only."""
from pathlib import Path
import hashlib
import json
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path.cwd() / 'bench/unified'))
import blender_job
import cycles_policy


def measure(params):
    assert bpy.app.version_string == '5.3.0' and bpy.app.build_hash == b'02f0899d78e3'
    sc = blender_job.load(params)
    r = sc.render
    r.engine = 'CYCLES'
    c = sc.cycles
    c.samples = 256
    c.time_limit = 0.0
    c.use_animated_seed = False
    policy = cycles_policy.configure(sc, True)
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == 'METAL'
    prefs.metalrt = 'ON'
    assert any(d.use for d in prefs.devices)
    assert params['saved'] == {k: getattr(c, k) for k in params['saved']}
    # Restrict diagnostic rays to the same frame coordinates with eight pixels of padding.
    r.use_border = True
    r.use_crop_to_border = False
    r.border_min_x, r.border_max_x = 472 / 1280, 760 / 1280
    r.border_min_y, r.border_max_y = 8 / 720, 120 / 720
    fmt = r.image_settings
    fmt.file_format, fmt.color_mode, fmt.color_depth, fmt.exr_codec = 'OPEN_EXR', 'RGB', '32', 'NONE'
    foot, body = sc.objects['foot'], sc.objects['body']
    mat = foot.active_material
    fabric = body.active_material
    def uniform(rgb):
        m = mat.copy()
        shader, = [n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
        assert not shader.inputs["Base Color"].is_linked
        shader.inputs["Base Color"].default_value = (rgb, rgb, rgb, 1.0)
        return m
    sc.view_layers[0].update()
    vs = np.asarray([tuple(foot.matrix_world @ v.co) for v in foot.data.vertices])
    print('foot bbox',vs.min(0),vs.max(0),list(foot.scale),list(foot.location), flush=True)
    assert np.allclose(vs.min(0), [-.054,-.054,0.], atol=1e-6)
    assert np.allclose(vs.max(0), [.054,.054,.003], atol=1e-6)
    assert foot.parent is None and np.linalg.norm(foot.rotation_euler[:]) < 1e-6
    assert np.linalg.norm(foot.location[:2]) < 1e-6
    start = tuple(foot.scale)
    initial_z = foot.location.z
    path = Path(params['scratch'])
    for variant in params['cases']:
        override = variant == 'same'
        scale = (int(variant) / 54) if variant.isdecimal() else 1.0
        foot.scale = start[0]*scale, start[1]*scale, start[2]
        foot.location.z = initial_z + {'up':.0001, 'down':-.0001}.get(variant, 0.0)
        body.active_material = fabric
        foot.active_material = fabric if override else mat
        if variant in {"grey", "blackbody", "blackfoot", "black"}:
            alt = uniform(((128 / 255 + .055) / 1.055)**2.4 if variant == "grey" else 0.)
            if variant != "blackfoot":
                body.active_material = alt
            if variant != "blackbody":
                foot.active_material = alt
        for dev in (['GPU','CPU'] if variant == 'orig' else ['GPU']):
            c.device = dev
            measures = []
            for seed in [233,9941]:
                c.seed = seed
                assert bpy.ops.render.render(write_still=False) == {'FINISHED'}
                assert c.samples == 256 and c.device == dev and prefs.metalrt == 'ON'
                assert cycles_policy.receipt(sc,True) == policy
                tmp = path/'roi.exr'
                bpy.data.images['Render Result'].save_render(str(tmp), scene=sc)
                im = bpy.data.images.load(str(tmp),check_existing=False)
                assert list(im.size) == [1280,720]
                px = np.empty((720,1280,4),dtype=np.float32)
                im.pixels.foreach_get(px.ravel())
                bpy.data.images.remove(im)
                tmp.unlink()
                box = px[::-1][608:704,480:752,:3].copy()
                assert np.isfinite(box).all() and box.max()>0 and not np.any(px[360,50,:3])
                measures.append(dict(seed=seed, mean=float(box.astype(float).mean()), sha256=hashlib.sha256(box).hexdigest()))
            rec = dict(variant=variant,device=dev, spps=256, means=measures,mean=sum(m['mean'] for m in measures)/2)
            (path / f'{variant}-{dev}.json').write_text(json.dumps(rec))
            print('CONTROL',json.dumps(rec),flush=True)


if __name__ == '__main__':
    measure(json.loads(sys.argv[-1]))
