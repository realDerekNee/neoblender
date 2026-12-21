"""Blender background Cycles camera test, from F000 to F180 with lossless RGB encoding.
Use the same persistent scene, seed, adaptive setting and OIDN as the video line.
The render result is written to one temporary PNG in the job folder and piped to
the encoder. Report the all-in time and the measured time inside the render calls.
"""

import json
import os
import subprocess
import sys
sys.path.append("bench/integrated")
import time
from pathlib import Path

import bpy
import numpy as np
assert bpy.app.build_hash == b'02f0899d78e3'

folder, sample, *bounds = sys.argv[sys.argv.index("--") + 1 :]
first, stop = map(int, bounds) if bounds else (0, 181)
assert 0 <= first < stop <= 181
suffix = f"-{first:03d}-{stop - 1:03d}" if bounds else ""
root = Path(folder).resolve()
root.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
assert (scene.frame_start, scene.frame_end) == (0, 180)
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for device in prefs.devices:
    device.use = device.type == "METAL"
gpu = [d.name for d in prefs.devices if d.use]
assert gpu
r = scene.render
r.engine = "CYCLES"
r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 1080, 100
r.use_persistent_data = True
r.dither_intensity = 0
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGB"
r.image_settings.color_depth = "8"
r.image_settings.compression = 0
c = scene.cycles
c.device = "GPU"
c.use_denoising = True
c.denoiser = "OPENIMAGEDENOISE"
c.denoising_use_gpu = True
c.use_adaptive_sampling = False
c.samples = int(sample)
c.seed = 0
sys.path.insert(0, str(Path(__file__).resolve().parent))
from product_controls import receipt, check
from scene_profile import from_file
saved = from_file(root.parent / "v13","film")
assert int(sample) in (96,256)
is_ref = int(sample) == 256
if is_ref:
    c.use_denoising = False
    c.seed = 587
    # Only split the untimed, non-denoised reference, using native Cycles tiles.
    # Keep camera, path depth, sampling sequence and final film exactly as authored.
    c.tile_size = 512
    assert c.tile_size == 512
transport = check(receipt(scene, prefs), saved)
assert len(transport['metal'])==1 and 'Apple M4 Pro' in transport['metal'][0]
def sensor(i):
    path=root/f'f{sample}-{i:03d}.exr'
    r.image_settings.file_format='OPEN_EXR'
    r.image_settings.color_depth='32'
    r.image_settings.exr_codec='NONE'
    result=bpy.data.images['Render Result']
    result.save_render(str(path),scene=scene)
    img=bpy.data.images.load(str(path),check_existing=False)
    assert tuple(img.size)==(1920,1080)
    pixels=np.empty((1080,1920,4),'<f4')
    img.pixels.foreach_get(pixels.ravel())
    rgb=pixels[::-1,:,:3].copy()
    assert np.isfinite(rgb).all() and rgb.max()>0
    rgb.tofile(path.with_suffix('.f32'))
    bpy.data.images.remove(img)
    path.unlink()
    r.image_settings.file_format='PNG'
    r.image_settings.color_mode='RGB'
    r.image_settings.color_depth='8'
    r.image_settings.compression=0

dest = root / f"cycles{sample}{suffix}.mp4"
temp = root / f"frame-{os.getpid()}.png"
r.filepath = str(temp)
assert not dest.exists() and not temp.exists()
cmd = [
    "ffmpeg",
    "-loglevel",
    "error",
    "-f",
    "image2pipe",
    "-framerate",
    "30",
    "-vcodec",
    "png",
    "-i",
    "pipe:0",
    "-c:v",
    "libx264rgb",
    "-pix_fmt",
    "rgb24",
    "-crf",
    "0",
    "-preset",
    "ultrafast",
    "-movflags",
    "+faststart",
    str(dest),
]
frames = []
start = time.perf_counter()
with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
    for i in range(first, stop):
        if i > first and time.time()+max(14, 2.5 * max(frames)) >= float(os.environ['INTEGRATED_STOP_AT']):
            print('SEGMENT_LIMIT', i,flush=True)
            stop=i
            break
        scene.frame_set(i)
        t = time.perf_counter()
        assert bpy.ops.render.render(write_still=True) == {"FINISHED"}
        frames.append(time.perf_counter() - t)
        if check(receipt(scene, prefs), saved) != dict(transport, frame=i):
            raise ValueError("animated transport mismatch")
        assert c.use_denoising != is_ref and not c.use_adaptive_sampling
        assert c.samples==int(sample) and c.seed==(587 if is_ref else 0)
        if is_ref:assert c.tile_size == 512
        sensor(i)
        if i == 90:
            (root / f"cycles{sample}-090.png").write_bytes(temp.read_bytes())
        proc.stdin.write(temp.read_bytes())
        temp.unlink()
        print("FRAME", i, frames[-1], flush=True)
    proc.stdin.close()
    assert proc.wait() == 0
wall = time.perf_counter() - start
data = {
    "first": first,
    "stop": stop,
    "times": frames, "tile_size":c.tile_size,
    "seconds": wall, "linear":True, "reference":is_ref, "build":bpy.app.build_hash.decode(),
    "render": sum(frames),
    "transport": transport,
    "device": gpu,
    "blender": bpy.app.version_string,
    "spp": c.samples,
    "source": bpy.data.filepath,
    "movie": str(dest),
}
print("FILMJSON", json.dumps(data), flush=True)
