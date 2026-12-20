"""Run inside Blender, with the same .blend as the animation. Save native RGB PNGs."""
import bpy
import json
import os
from pathlib import Path
import sys
import time
import tempfile

studio = os.getenv('NB_CYCLES_STUDIO_DISPLAY')
if studio:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from film_display import display, linear, GRADE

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
scene.render.image_settings.compression = 0
scene.render.dither_intensity = 0.
scene.cycles.denoiser = 'OPENIMAGEDENOISE'
scene.cycles.denoising_use_gpu = True
for sample in samples.split(','):
    is_ref = sample.startswith('r')
    count, sep, value = sample.lstrip('r').partition('@')
    n = int(count)
    threshold = float(value) if sep else None
    if n <= 0 or (sep and (is_ref or not 0 < threshold <= 1)):
        raise ValueError('expected N, rN or N@threshold for Cycles')
    scene.cycles.use_adaptive_sampling = bool(sep)
    if sep:
        scene.cycles.adaptive_threshold = threshold
        scene.cycles.adaptive_min_samples = 4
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
        if studio:
            # Retain linear HDR until the shared Studio look. Include the
            # intermediate output, conversion and PNG write in wall time.
            with tempfile.TemporaryDirectory(dir=out) as work:
                exr = Path(work) / 'linear.exr'
                scene.render.image_settings.file_format = 'OPEN_EXR'
                scene.render.image_settings.color_mode = 'RGBA'
                scene.render.image_settings.color_depth = '32'
                scene.render.image_settings.exr_codec = 'NONE'
                scene.render.filepath = str(exr)
                bpy.ops.render.render(write_still=True)
                display(studio, linear(exr), path)
        else:
            bpy.ops.render.render(write_still=True)
        elapsed = time.perf_counter() - t
        assert path.exists()
        print('CYCLESJSON', json.dumps(dict(device=gpus, frame=f, spp=n, oidn=not is_ref, seconds=elapsed,
            studio_grade=GRADE if studio else None, threshold=threshold, min_samples=4 if sep else None, seed=scene.cycles.seed,
            started=started, ended=time.monotonic(),
            blender=bpy.app.version_string, path=str(path))),flush=True)
