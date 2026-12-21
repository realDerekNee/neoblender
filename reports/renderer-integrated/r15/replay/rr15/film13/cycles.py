"""Run inside Blender, with the same .blend as the animation. Save native RGB PNGs."""
import bpy
import json
import os
from pathlib import Path
import sys
import time

out_dir, numbers, samples = sys.argv[sys.argv.index("--")+1:]
out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'METAL'
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == 'METAL'
gpus = [dev.name for dev in prefs.devices if dev.use and dev.type == 'METAL']
assert gpus
scene.cycles.device = 'GPU'
scene.render.engine = 'CYCLES'
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.render.resolution_percentage = 100
scene.render.use_persistent_data = True
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_depth = '8'
scene.render.image_settings.compression = 45  # lossless, untimed references only
scene.render.dither_intensity = 0.
scene.cycles.denoiser = 'OPENIMAGEDENOISE'
scene.cycles.denoising_use_gpu = True
scene.cycles.use_adaptive_sampling = False
integrated = out.parent / "v13/saved-controls.json"
assert integrated.is_file()
sys.path.insert(0,str(Path.cwd()/"bench/integrated"))
if integrated.exists():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrated"))
    from product_controls import receipt, check
    from scene_profile import from_file
    scene.render.dither_intensity = 0
for sample in samples.split(','):
    is_ref = sample.startswith('r')
    n = int(sample.lstrip('r'))
    scene.cycles.samples = n
    scene.cycles.use_denoising = not is_ref
    scene.cycles.seed = 587 if is_ref else 0
    (out / sample).mkdir(exist_ok=True)
    for f in map(int,numbers.split(',')):
        path = out / sample / f'{f:03d}.png'
        if path.exists():
            continue
        # A long sequence can resume on a fresh lease between complete images.
        if time.monotonic() + 25 > float(os.environ.get('NB_BENCH_DEADLINE', 'inf')):
            break
        scene.frame_set(f)
        scene.render.filepath = str(path)
        started = time.monotonic()
        t = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        elapsed = time.perf_counter() - t
        if integrated.exists():
            check(receipt(scene, prefs), from_file(integrated.parent, 'film'))
        assert path.exists()
        print('CYCLESJSON', json.dumps(dict(device=gpus, frame=f, spp=n, oidn=not is_ref, seconds=elapsed,
            transport=receipt(scene,prefs),started=started, ended=time.monotonic(),
            blender=bpy.app.version_string, path=str(path))),flush=True)
